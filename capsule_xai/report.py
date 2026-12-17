"""Turn frame-level predictions of one capsule study into a traceable written report.

`aggregate_study` collects the evidence for each class across the study's frames.
`template_report` writes a report in which every sentence comes from that evidence and the
knowledge base. `llm_messages` builds a prompt that asks a language model to write the same
report from the same facts, and `verify_and_repair` removes any sentence that names a finding
the evidence does not support and adds back any finding the model left out.
"""
import json

import numpy as np

from .faithfulness import check, extract_mentions, split_sentences
from .kb import CLASSES, KB, LANDMARKS

DISCLAIMER = "Automated research prototype; every finding needs review by a clinician."


def frame_index(frame_id):
    stem = frame_id.rsplit(".", 1)[0]
    try:
        return int(stem.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return 0


def study_id(frame_id):
    return frame_id.rsplit(".", 1)[0].rsplit("_", 1)[0]


def aggregate_study(frame_ids, probs, classes=CLASSES, thr=0.5, min_frames=2, high=0.9,
                    regions=None):
    """Evidence per class for one study.

    A finding or landmark is reported when at least `min_frames` frames reach probability
    `thr`, or one frame reaches `high`. `regions` maps a frame id to a short text such as
    "upper left" taken from its explanation map.
    """
    probs = np.asarray(probs, dtype=float)
    order = np.argsort([frame_index(f) for f in frame_ids], kind="stable")
    frame_ids = [frame_ids[i] for i in order]
    probs = probs[order]
    evidence = {}
    for j, cls in enumerate(classes):
        if KB[cls]["kind"] not in ("finding", "landmark"):
            continue
        p = probs[:, j]
        hits = np.where(p >= thr)[0]
        if len(hits) >= min_frames or p.max() >= high:
            top = int(np.argmax(p))
            idx = hits if len(hits) else np.array([top])
            evidence[cls] = {
                "n_frames": int(len(hits)),
                "max_prob": round(float(p.max()), 3),
                "first_frame": frame_index(frame_ids[int(idx.min())]),
                "last_frame": frame_index(frame_ids[int(idx.max())]),
                "top_frame": frame_index(frame_ids[top]),
                "region": (regions or {}).get(frame_ids[top]),
            }
    rv = classes.index("Reduced Mucosal View") if "Reduced Mucosal View" in classes else None
    reduced = float(np.mean(probs.argmax(1) == rv)) if rv is not None else 0.0
    return {
        "study_id": study_id(frame_ids[0]) if frame_ids else "",
        "n_frames": len(frame_ids),
        "evidence": evidence,
        "present": sorted(evidence),
        "reduced_view_fraction": round(reduced, 3),
    }


def _finding_sentence(cls, ev):
    span = (f"frame {ev['first_frame']}" if ev["first_frame"] == ev["last_frame"]
            else f"frames {ev['first_frame']} to {ev['last_frame']}")
    n = max(ev["n_frames"], 1)
    s = (f"{KB[cls]['term'].capitalize()} in {n} frame{'s' if n != 1 else ''} ({span}); "
         f"peak confidence {ev['max_prob']:.2f} at frame {ev['top_frame']}")
    if ev.get("region"):
        s += f", where the model's attention is in the {ev['region']} of the image"
    return s + "."


def template_report(study):
    ev = study["evidence"]
    findings = sorted([c for c in ev if KB[c]["kind"] == "finding"],
                      key=lambda c: (-KB[c]["urgency"], -ev[c]["max_prob"]))
    lines = [f"Capsule study {study['study_id']}: {study['n_frames']} frames analysed."]
    seen = [c for c in LANDMARKS if c in ev]
    if seen:
        lines.append("Landmarks seen: " + "; ".join(
            f"{KB[c]['term']} (frames {ev[c]['first_frame']} to {ev[c]['last_frame']})" for c in seen) + ".")
    if findings:
        lines.append("Findings:")
        lines += [f"{i}. {_finding_sentence(c, ev[c])}" for i, c in enumerate(findings, 1)]
        top = findings[0]
        lines.append(f"Impression: {KB[top]['term']} is the most important finding; "
                     f"{KB[top]['note']}.")
        if len(findings) > 1:
            lines.append("Also reported: " + ", ".join(KB[c]["term"] for c in findings[1:]) + ".")
    else:
        lines.append("Findings: nothing abnormal reached the reporting threshold.")
    if study["reduced_view_fraction"] >= 0.1:
        lines.append(f"Visibility was reduced in {study['reduced_view_fraction']:.0%} of frames, "
                     "so small lesions may be missed.")
    lines.append(DISCLAIMER)
    return "\n".join(lines)


def llm_messages(study):
    facts = {
        "study_id": study["study_id"],
        "frames_analysed": study["n_frames"],
        "landmarks_seen": [KB[c]["term"] for c in LANDMARKS if c in study["evidence"]],
        "findings": [
            {"finding": KB[c]["term"], **study["evidence"][c], "meaning": KB[c]["note"]}
            for c in study["evidence"] if KB[c]["kind"] == "finding"
        ],
        "reduced_view_fraction": study["reduced_view_fraction"],
    }
    system = ("You write short capsule endoscopy reports for clinicians. Use only the facts "
              "given. Do not add, guess or rule out any finding that is not in the facts. "
              "Name every finding in the facts. Mention uncertainty when confidence is below 0.7.")
    user = ("Facts (JSON):\n" + json.dumps(facts, indent=1) +
            "\n\nWrite the report in 4 to 8 sentences: landmarks, findings with frame numbers, "
            "an impression, and a final line saying it needs clinician review.")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def verify_and_repair(text, study):
    """Drop sentences naming unsupported findings; append missing ones; report what changed."""
    present = set(study["present"])
    kept, dropped = [], []
    for sent in split_sentences(text):
        m = extract_mentions(sent)
        bad = [c for c, s in m.items() if (s == "affirmed" and c not in present)
               or (s == "negated" and c in present)]
        (dropped if bad else kept).append(sent)
    repaired = " ".join(kept)
    missing = check(repaired, present)["omitted"]
    for cls in missing:
        repaired += " " + _finding_sentence(cls, study["evidence"][cls])
    if DISCLAIMER.split(";")[0].lower() not in repaired.lower():
        repaired += " " + DISCLAIMER
    return repaired.strip(), {"dropped_sentences": len(dropped), "added_findings": missing}


def study_level_scores(pred_sets, true_sets, classes):
    """Precision, recall and F1 of the reported classes against the labels of each study."""
    out, tp_all, fp_all, fn_all = {}, 0, 0, 0
    for c in classes:
        tp = sum(1 for s in pred_sets if c in pred_sets[s] and c in true_sets.get(s, set()))
        fp = sum(1 for s in pred_sets if c in pred_sets[s] and c not in true_sets.get(s, set()))
        fn = sum(1 for s in pred_sets if c not in pred_sets[s] and c in true_sets.get(s, set()))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        out[c] = {"precision": round(p, 3), "recall": round(r, 3),
                  "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0, "support": tp + fn}
        tp_all, fp_all, fn_all = tp_all + tp, fp_all + fp, fn_all + fn
    p = tp_all / (tp_all + fp_all) if tp_all + fp_all else 0.0
    r = tp_all / (tp_all + fn_all) if tp_all + fn_all else 0.0
    out["micro"] = {"precision": round(p, 3), "recall": round(r, 3),
                    "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}
    return out

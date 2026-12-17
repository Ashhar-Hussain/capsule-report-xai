"""Run the study end to end on one fold of the official Kvasir-Capsule splits.

1. Fine-tune an image model on one split, test on the other (different patients' videos).
2. Explain predictions with Grad-CAM and score the maps against clinicians' boxes.
3. Group test frames into studies (one per video), write a template report and a
   language-model report from the same evidence, check both for unsupported or missing
   findings, and repair the model's report.
4. Compare with a vision-language model (BiomedCLIP): zero-shot and a linear probe.

Results are printed between RESULTS_JSON_START and RESULTS_JSON_END and saved to --out.
"""
import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from . import xai
from .data import index_images, read_boxes, read_split
from .faithfulness import check
from .kb import CLASSES, KB, REPORTABLE
from .metrics import bootstrap_ci, classification_report
from .report import (aggregate_study, llm_messages, study_id, study_level_scores,
                     template_report, verify_and_repair)

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def to_tensor(img, size):
    img = img.resize((size, size), Image.BILINEAR)
    a = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return (a - MEAN) / STD


def train_tf(size):
    def f(img):
        w, h = img.size
        s = float(torch.empty(1).uniform_(0.75, 1.0))
        cw, ch = max(1, int(w * s)), max(1, int(h * s))
        x = int(torch.randint(0, w - cw + 1, (1,)))
        y = int(torch.randint(0, h - ch + 1, (1,)))
        img = img.crop((x, y, x + cw, y + ch))
        if torch.rand(1) < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        if torch.rand(1) < 0.5:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
        k = int(torch.randint(0, 4, (1,)))
        return to_tensor(img.rotate(90 * k) if k else img, size)
    return f


def eval_tf(size):
    return lambda img: to_tensor(img, size)


class Frames(Dataset):
    def __init__(self, items, index, tf):
        self.items = [(index[os.path.splitext(f)[0]], CLASSES.index(lab), f)
                      for f, lab in items if os.path.splitext(f)[0] in index and lab in CLASSES]
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y, _ = self.items[i]
        return self.tf(Image.open(path).convert("RGB")), y


class TinyCNN(torch.nn.Module):
    """Small network for fast tests without downloads."""

    def __init__(self, n_classes):
        super().__init__()
        c = torch.nn
        self.features = c.Sequential(
            c.Sequential(c.Conv2d(3, 16, 3, 2, 1), c.ReLU()),
            c.Sequential(c.Conv2d(16, 32, 3, 2, 1), c.ReLU()))
        self.head = c.Linear(32, n_classes)

    def forward(self, x):
        return self.head(self.features(x).mean(dim=(2, 3)))


def make_model(name, pretrained):
    if name == "tiny-cnn":
        return TinyCNN(len(CLASSES))
    import timm
    return timm.create_model(name, pretrained=pretrained, num_classes=len(CLASSES))


def amp(device):
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda")


def train(model, ds, args, device):
    counts = np.bincount([y for _, y, _ in ds.items], minlength=len(CLASSES)).astype(float)
    w_cls = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    sampler = WeightedRandomSampler(torch.tensor([w_cls[y] for _, y, _ in ds.items], dtype=torch.double),
                                    num_samples=len(ds), replacement=True)
    dl = DataLoader(ds, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                    pin_memory=device == "cuda", drop_last=len(ds) > args.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(dl),
                                                pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    lossf = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    model.train()
    for ep in range(args.epochs):
        t, tot, n = time.time(), 0.0, 0
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with amp(device):
                loss = lossf(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot, n = tot + loss.item() * len(y), n + len(y)
        log(f"epoch {ep + 1}/{args.epochs}: loss {tot / max(n, 1):.4f} ({time.time() - t:.0f} s)")
    return {"train_class_counts": {c: int(counts[i]) for i, c in enumerate(CLASSES)}}


@torch.no_grad()
def predict(model, ds, args, device):
    model.eval()
    dl = DataLoader(ds, batch_size=args.batch * 2, shuffle=False, num_workers=args.workers)
    out = []
    for x, _ in dl:
        with amp(device):
            out.append(torch.softmax(model(x.to(device)).float(), 1).cpu())
    return torch.cat(out).numpy()


def explain(model, ds, probs, boxes, args, device, per_class=40):
    """Pointing game and energy-in-box on correctly classified abnormal frames with boxes."""
    cam_fn = xai.GradCAM(model)
    model.eval()
    by_class = defaultdict(list)
    for i, (path, y, f) in enumerate(ds.items):
        stem = os.path.splitext(f)[0]
        if KB[CLASSES[y]]["kind"] == "finding" and stem in boxes and probs[i].argmax() == y:
            by_class[CLASSES[y]].append(i)
    rows = {}
    for cls, idxs in by_class.items():
        hits, energy, area = [], [], []
        for i in idxs[:per_class]:
            path, y, f = ds.items[i]
            img = Image.open(path).convert("RGB")
            w, h = img.size
            x = to_tensor(img, args.size)[None].to(device)
            cam, _ = cam_fn(x, torch.tensor([y], device=device))
            cam = cam[0].float().cpu()
            x1, y1, x2, y2 = boxes[os.path.splitext(f)[0]]
            sx, sy = args.size / w, args.size / h
            box = (x1 * sx, y1 * sy, x2 * sx, y2 * sy)
            hits.append(xai.pointing_hit(cam, box))
            energy.append(xai.energy_in_box(cam, box))
            area.append(xai.box_area_fraction(box, args.size))
        rows[cls] = {"n": len(hits), "pointing_accuracy": round(float(np.mean(hits)), 3),
                     "energy_in_box": round(float(np.mean(energy)), 3),
                     "box_area_fraction": round(float(np.mean(area)), 3)}
    if rows:
        n = sum(r["n"] for r in rows.values())
        rows["all"] = {k: round(sum(r[k] * r["n"] for r in rows.values()) / n, 3)
                       for k in ("pointing_accuracy", "energy_in_box", "box_area_fraction")}
        rows["all"]["n"] = n
    return rows, cam_fn


def region_of(cam_fn, ds, i, args, device):
    path, y, f = ds.items[i]
    x = to_tensor(Image.open(path).convert("RGB"), args.size)[None].to(device)
    cam, out = cam_fn(x)
    return xai.region_name(cam[0].float().cpu())


def load_llm(name, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    dtype = torch.float16 if device == "cuda" else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
    model = model.to(device).eval()

    @torch.no_grad()
    def generate(messages, max_new_tokens=320):
        enc = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                      return_dict=True)
        ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                             do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
    return generate


def reports(ds, probs, cam_fn, args, device):
    studies = defaultdict(list)
    for i, (_, y, f) in enumerate(ds.items):
        studies[study_id(f)].append(i)
    generate = load_llm(args.llm, device) if args.llm and args.llm_studies > 0 else None
    pred_sets, true_sets, rows, examples = {}, {}, [], {}
    for k, (sid, idxs) in enumerate(sorted(studies.items())):
        fids = [ds.items[i][2] for i in idxs]
        p = probs[idxs]
        st = aggregate_study(fids, p, thr=args.thr, min_frames=args.min_frames)
        regions = {}
        if cam_fn is not None:
            for cls, ev in st["evidence"].items():
                j = next(i for i in idxs if int(ds.items[i][2].rsplit("_", 1)[1].split(".")[0]) == ev["top_frame"])
                regions[ds.items[j][2]] = region_of(cam_fn, ds, j, args, device)
            st = aggregate_study(fids, p, thr=args.thr, min_frames=args.min_frames, regions=regions)
        truth = {CLASSES[ds.items[i][1]] for i in idxs} & set(REPORTABLE)
        pred_sets[sid], true_sets[sid] = set(st["present"]), truth
        tpl = template_report(st)
        row = {"study": sid, "n_frames": st["n_frames"], "present": st["present"],
               "truth": sorted(truth), "template": check(tpl, st["present"])}
        if generate and k < args.llm_studies:
            raw = generate(llm_messages(st))
            fixed, info = verify_and_repair(raw, st)
            row.update(llm_raw=check(raw, st["present"]), llm_repaired=check(fixed, st["present"]),
                       repair=info)
            if len(examples) < 3 and st["present"]:
                examples[sid] = {"template": tpl, "llm_raw": raw, "llm_repaired": fixed}
        elif len(examples) < 3 and st["present"]:
            examples[sid] = {"template": tpl}
        rows.append(row)

    def rate(key, field):
        vals = [r[key][field] for r in rows if key in r]
        if not vals:
            return None
        return round(float(np.mean([bool(v) if not isinstance(v, bool) else v for v in vals])), 3)

    summary = {"n_studies": len(rows),
               "study_level_detection": study_level_scores(pred_sets, true_sets, REPORTABLE)}
    for key in ("template", "llm_raw", "llm_repaired"):
        if any(key in r for r in rows):
            summary[key] = {
                "n": sum(key in r for r in rows),
                "faithful_share": rate(key, "faithful"),
                "share_with_unsupported_finding": rate(key, "unsupported"),
                "share_with_omitted_finding": rate(key, "omitted"),
                "share_with_contradiction": rate(key, "contradicted"),
            }
    return summary, rows, examples


def vlm(train_ds, test_ds, probs_test, args, device):
    import open_clip
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    name = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    model, preprocess = open_clip.create_model_from_pretrained(name)
    tok = open_clip.get_tokenizer(name)
    model = model.to(device).eval()
    desc = {"Normal": "normal small bowel mucosa", "Ileo-cecal valve": "the ileocecal valve",
            "Reduced Mucosal View": "mucosa hidden by bubbles and debris", "Pylorus": "the pylorus",
            "Angiectasia": "angiectasia, a small red vascular lesion",
            "Foreign Bodies": "a foreign body in the lumen", "Erosion": "a mucosal erosion",
            "Ulcer": "an ulcer with a white fibrin base", "Lymphangiectasia": "lymphangiectasia, white dilated lacteals",
            "Erythematous": "erythema, red inflamed mucosa", "Blood": "fresh blood in the lumen"}
    rng = np.random.default_rng(0)

    def sample(ds, per):
        by = defaultdict(list)
        for i, (_, y, _) in enumerate(ds.items):
            by[y].append(i)
        return sorted(sum((list(rng.permutation(v)[:per]) for v in by.values()), []))

    @torch.no_grad()
    def embed(ds, idxs):
        feats = []
        for s in range(0, len(idxs), 128):
            x = torch.stack([preprocess(Image.open(ds.items[i][0]).convert("RGB")) for i in idxs[s:s + 128]])
            f = model.encode_image(x.to(device)).float()
            feats.append(torch.nn.functional.normalize(f, dim=-1).cpu())
        return torch.cat(feats)

    te = sample(test_ds, args.vlm_test_per_class)
    tr = sample(train_ds, args.vlm_train_per_class)
    yte = np.array([test_ds.items[i][1] for i in te])
    ytr = np.array([train_ds.items[i][1] for i in tr])
    fte, ftr = embed(test_ds, te), embed(train_ds, tr)
    with torch.no_grad():
        t = tok([f"this is a capsule endoscopy image of {desc[c]}" for c in CLASSES]).to(device)
        tf = torch.nn.functional.normalize(model.encode_text(t).float(), dim=-1).cpu()
    zs = (fte @ tf.T).argmax(1).numpy()
    clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(ftr.numpy(), ytr)
    lp = clf.predict(fte.numpy())
    cnn = probs_test[te].argmax(1)
    labels = sorted(set(yte))
    f1 = lambda p: round(float(f1_score(yte, p, labels=labels, average="macro", zero_division=0)), 4)
    return {"test_frames": len(te), "train_frames_probe": len(tr),
            "macro_f1_zero_shot_biomedclip": f1(zs), "macro_f1_linear_probe_biomedclip": f1(lp),
            "macro_f1_finetuned_cnn_same_frames": f1(cnn)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--splits", default=None, help="folder with split_0.csv and split_1.csv")
    ap.add_argument("--metadata", default=None)
    ap.add_argument("--train-split", type=int, default=0)
    ap.add_argument("--model", default="convnext_tiny.fb_in22k_ft_in1k")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--min-frames", type=int, default=2)
    ap.add_argument("--llm", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--llm-studies", type=int, default=40)
    ap.add_argument("--skip-xai", action="store_true")
    ap.add_argument("--skip-vlm", action="store_true")
    ap.add_argument("--vlm-test-per-class", type=int, default=150)
    ap.add_argument("--vlm-train-per-class", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0, help="debug: cap frames per split")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    torch.manual_seed(0)
    np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    index = index_images(args.images)
    split = lambda k: read_split(os.path.join(args.splits, f"split_{k}.csv") if args.splits else k)
    tr_items, te_items = split(args.train_split), split(1 - args.train_split)
    if args.limit:
        tr_items, te_items = tr_items[:args.limit], te_items[:args.limit]
    train_ds = Frames(tr_items, index, train_tf(args.size))
    test_ds = Frames(te_items, index, eval_tf(args.size))
    log(f"device {device}; images indexed {len(index)}; train {len(train_ds)}; test {len(test_ds)}")
    res = {"fold": f"train split_{args.train_split} -> test split_{1 - args.train_split}",
           "model": args.model, "epochs": args.epochs, "image_size": args.size,
           "n_train": len(train_ds), "n_test": len(test_ds)}

    model = make_model(args.model, not args.no_pretrained).to(device)
    t0 = time.time()
    res.update(train(model, train_ds, args, device))
    res["train_minutes"] = round((time.time() - t0) / 60, 1)
    probs = predict(model, test_ds, args, device)
    y = np.array([it[1] for it in test_ds.items])
    pred = probs.argmax(1)
    res["frame_level"] = classification_report(y, pred, CLASSES)
    present = np.unique(y)
    res["frame_level"]["macro_f1_present_ci95_frame_bootstrap"] = bootstrap_ci(
        y, pred, lambda a, b: f1_score(a, b, labels=present, average="macro", zero_division=0), n=300)
    np.save(os.path.join(args.out, f"probs_test_split{1 - args.train_split}.npy"), probs)
    log("frame level:", json.dumps({k: v for k, v in res["frame_level"].items()
                                    if k not in ("per_class", "confusion")}))

    cam_fn = None
    if not args.skip_xai:
        boxes = read_boxes(args.metadata)
        res["explanations"], cam_fn = explain(model, test_ds, probs, boxes, args, device)
        res["n_boxes_found"] = len(boxes)
        log("explanations:", json.dumps(res["explanations"].get("all", {})))
    res["reports"], rows, examples = reports(test_ds, probs, cam_fn, args, device)
    res["report_examples"] = examples
    with open(os.path.join(args.out, "study_rows.json"), "w") as f:
        json.dump(rows, f, indent=1)
    log("reports:", json.dumps({k: v for k, v in res["reports"].items() if k != "study_level_detection"}))
    if not args.skip_vlm:
        try:
            res["vlm"] = vlm(train_ds, test_ds, probs, args, device)
            log("vlm:", json.dumps(res["vlm"]))
        except Exception as e:  # keep the main results if the VLM download fails
            res["vlm_error"] = repr(e)[:300]
    with open(os.path.join(args.out, f"summary_train{args.train_split}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("RESULTS_JSON_START")
    print(json.dumps({k: v for k, v in res.items() if k not in ("report_examples",)}, separators=(",", ":")))
    print("RESULTS_JSON_END")
    print("EXAMPLES_JSON_START")
    print(json.dumps(res["report_examples"], separators=(",", ":")))
    print("EXAMPLES_JSON_END", flush=True)
    return res


if __name__ == "__main__":
    main()

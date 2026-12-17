"""Check that a written report states exactly the findings the evidence supports.

`extract_mentions` finds every finding or landmark named in a text and whether it is
affirmed or negated ("no ulcer", "without bleeding"). `check` compares those mentions with
the set the evidence supports and returns unsupported mentions (hallucinations), omissions
and contradictions.
"""
import re

from .kb import KB, REPORTABLE

NEG_CUES = ["no", "not", "without", "absent", "negative for", "free of",
            "no evidence of", "nor", "ruled out", "rules out", "none"]
_SENT = re.compile(r"(?<=[.!?;])\s+|\n+")
_CLAUSE = re.compile(r"[,;:()]|\bbut\b|\bhowever\b|\band\b|\bwhile\b|\bwhereas\b")


def _patterns():
    pats = {}
    for cls in REPORTABLE:
        syn = sorted(KB[cls]["synonyms"], key=len, reverse=True)
        pats[cls] = re.compile(r"\b(" + "|".join(re.escape(s) for s in syn) + r")\b", re.I)
    return pats


PATTERNS = _patterns()


def split_sentences(text):
    return [s.strip() for s in _SENT.split(text or "") if s.strip()]


def _negated(prefix):
    clause = _CLAUSE.split(prefix)[-1]
    words = re.findall(r"[a-z']+", clause.lower())[-6:]
    window = " " + " ".join(words) + " "
    return any(f" {cue} " in window for cue in NEG_CUES)


def extract_mentions(text):
    """Return {class: 'affirmed' | 'negated'}; an affirmed mention wins over a negated one."""
    out = {}
    for sent in split_sentences(text):
        taken = []  # spans already matched, so "fresh blood" is not also read as "blood"
        for cls, pat in sorted(PATTERNS.items(), key=lambda kv: -max(map(len, KB[kv[0]]["synonyms"]))):
            for m in pat.finditer(sent):
                if any(m.start() < e and s < m.end() for s, e in taken):
                    continue
                taken.append((m.start(), m.end()))
                status = "negated" if _negated(sent[: m.start()]) else "affirmed"
                if out.get(cls) != "affirmed":
                    out[cls] = status
    return out


def check(text, present):
    """Compare the mentions in `text` with the classes in `present` (supported by evidence)."""
    present = set(present) & set(REPORTABLE)
    mentions = extract_mentions(text)
    affirmed = {c for c, s in mentions.items() if s == "affirmed"}
    negated = {c for c, s in mentions.items() if s == "negated"}
    unsupported = sorted(affirmed - present)
    omitted = sorted(present - affirmed)
    contradicted = sorted(negated & present)
    return {
        "unsupported": unsupported,
        "omitted": omitted,
        "contradicted": contradicted,
        "n_present": len(present),
        "n_affirmed": len(affirmed),
        "faithful": not (unsupported or omitted or contradicted),
    }

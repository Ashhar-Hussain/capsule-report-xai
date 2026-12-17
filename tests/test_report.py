import numpy as np

from capsule_xai.faithfulness import check
from capsule_xai.kb import CLASSES
from capsule_xai.report import (aggregate_study, study_level_scores, template_report,
                                verify_and_repair)


def _probs(rows):
    p = np.zeros((len(rows), len(CLASSES)))
    for i, cls in enumerate(rows):
        p[i, CLASSES.index(cls)] = 0.95
        p[i, CLASSES.index("Normal")] += 0.05
    return p


def _study():
    rows = ["Normal", "Ulcer", "Ulcer", "Normal", "Pylorus", "Blood", "Normal"]
    fids = [f"abc123_{100 + i}.jpg" for i in range(len(rows))]
    return aggregate_study(fids, _probs(rows), regions={"abc123_101.jpg": "upper left"})


def test_aggregate_thresholds():
    st = _study()
    assert st["study_id"] == "abc123"
    # Ulcer: 2 frames; Pylorus and Blood: one frame at 0.95 >= high threshold.
    assert st["present"] == ["Blood", "Pylorus", "Ulcer"]
    assert st["evidence"]["Ulcer"]["first_frame"] == 101
    assert st["evidence"]["Ulcer"]["region"] == "upper left"


def test_template_report_is_faithful():
    st = _study()
    text = template_report(st)
    assert check(text, st["present"])["faithful"], text
    assert "upper left" in text and "clinician" in text


def test_verify_and_repair_removes_and_restores():
    st = _study()
    raw = "An ulcer is present. Angiectasia was also found. The pylorus was seen."
    fixed, info = verify_and_repair(raw, st)
    r = check(fixed, st["present"])
    assert r["faithful"], fixed
    assert info["dropped_sentences"] == 1 and info["added_findings"] == ["Blood"]


def test_study_level_scores():
    pred = {"a": {"Ulcer"}, "b": {"Blood", "Ulcer"}}
    true = {"a": {"Ulcer"}, "b": {"Blood"}}
    s = study_level_scores(pred, true, ["Ulcer", "Blood"])
    assert s["Ulcer"]["precision"] == 0.5 and s["Blood"]["recall"] == 1.0
    assert s["micro"]["f1"] == 0.8

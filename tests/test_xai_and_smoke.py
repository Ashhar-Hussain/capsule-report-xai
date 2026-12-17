import csv
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from PIL import Image  # noqa: E402

from capsule_xai import xai  # noqa: E402
from capsule_xai.kb import CLASSES  # noqa: E402
from capsule_xai.pipeline import TinyCNN, main  # noqa: E402


def test_gradcam_shape_and_range():
    model = TinyCNN(len(CLASSES)).eval()
    cam, out = xai.GradCAM(model)(torch.randn(2, 3, 32, 32))
    assert cam.shape == (2, 32, 32) and out.shape == (2, len(CLASSES))
    assert float(cam.min()) >= 0 and float(cam.max()) <= 1.0 + 1e-6


def test_pointing_and_regions():
    cam = torch.zeros(30, 30)
    cam[2, 27] = 1.0
    assert xai.region_name(cam) == "upper right"
    assert xai.pointing_hit(cam, (20, 0, 29, 5)) and not xai.pointing_hit(cam, (0, 0, 10, 10))
    assert xai.energy_in_box(cam, (20, 0, 29, 5)) == pytest.approx(1.0)


def test_pipeline_end_to_end_on_synthetic_frames(tmp_path):
    rng = np.random.default_rng(0)
    img_dir, split_dir = tmp_path / "images", tmp_path / "splits"
    img_dir.mkdir()
    split_dir.mkdir()
    labels = ["Normal", "Ulcer", "Blood", "Pylorus", "Reduced Mucosal View"]
    boxes = [["filename", "label", "x1", "y1", "x2", "y2"]]
    for k in (0, 1):
        rows = [["filename", "label"]]
        for v in range(3):
            for f in range(8):
                lab = labels[(f + v) % len(labels)]
                name = f"vid{k}{v}_{1000 + f}.jpg"
                arr = (rng.random((40, 40, 3)) * 60).astype("uint8")
                arr[..., CLASSES.index(lab) % 3] += 120
                Image.fromarray(arr).save(img_dir / name)
                rows.append([name, lab])
                boxes.append([name, lab, 5, 5, 30, 30])
        with open(split_dir / f"split_{k}.csv", "w", newline="") as fh:
            csv.writer(fh).writerows(rows)
    with open(tmp_path / "metadata.csv", "w", newline="") as fh:
        csv.writer(fh).writerows(boxes)
    res = main(["--images", str(img_dir), "--splits", str(split_dir), "--metadata",
                str(tmp_path / "metadata.csv"), "--model", "tiny-cnn", "--no-pretrained",
                "--size", "32", "--epochs", "1", "--batch", "8", "--workers", "0",
                "--llm", "", "--skip-vlm", "--out", str(tmp_path / "out")])
    assert res["n_train"] == 24 and res["n_test"] == 24
    assert "frame_level" in res and res["reports"]["n_studies"] == 3
    assert res["reports"]["template"]["faithful_share"] == 1.0
    assert (tmp_path / "out" / "summary_train0.json").exists()
    json.loads((tmp_path / "out" / "summary_train0.json").read_text())

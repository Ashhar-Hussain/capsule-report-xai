"""Download Kvasir-Capsule from OSF, index the images and load the official splits.

Kvasir-Capsule (Smedsrud et al., Scientific Data 2021) is released by its authors under CC BY 4.0;
it is downloaded at run time and never redistributed here.
"""
import csv
import os
import tarfile
import zipfile
from pathlib import Path

import requests

SPLITS_URL = "https://raw.githubusercontent.com/simula/kvasir-capsule/master/official_splits/split_{}.csv"
OSF_DOWNLOAD = "https://osf.io/download/{}/"
# Per-class archives in the project's labelled_images folder on OSF (project dv2ag).
LABELLED_TARS = {
    "ampulla_of_vater": "qgxyk", "angiectasia": "rka2f", "blood_fresh": "qyubw",
    "blood_hematin": "zptdx", "erosion": "sb7xq", "erythema": "a48sb", "foreign_body": "695nz",
    "ileocecal_valve": "8sz7f", "lymphangiectasia": "e56sf", "normal_clean_mucosa": "hx3tm",
    "polyp": "hxdep", "pylorus": "fmd6g", "reduced_mucosal_view": "v2mzk", "ulcer": "5m2xn",
}
METADATA_ID = "kzc8w"
# The 11 classes used by the official splits (ampulla, polyp and haematin are left out there).
NEEDED = ["angiectasia", "blood_fresh", "erosion", "erythema", "foreign_body", "ileocecal_valve",
          "lymphangiectasia", "normal_clean_mucosa", "pylorus", "reduced_mucosal_view", "ulcer"]


def download(url, dest, chunk=1 << 22):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for part in r.iter_content(chunk):
                f.write(part)
    return dest


def extract(archive, out_dir):
    archive = str(archive)
    if archive.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(out_dir)
    elif archive.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive) as t:
            t.extractall(out_dir, filter="data")


def fetch_labelled_images(root, classes=NEEDED, workers=4):
    """Download the per-class archives (in parallel), extract them and fetch metadata.csv."""
    from concurrent.futures import ThreadPoolExecutor
    root = Path(root)
    (root / "images").mkdir(parents=True, exist_ok=True)
    jobs = [(OSF_DOWNLOAD.format(LABELLED_TARS[c]), root / f"{c}.tar.gz") for c in classes]
    with ThreadPoolExecutor(workers) as pool:
        archives = list(pool.map(lambda job: download(*job), jobs))
    for archive in archives:
        extract(archive, root / "images")
        archive.unlink()
    meta = download(OSF_DOWNLOAD.format(METADATA_ID), root / "metadata.csv")
    return root / "images", meta


def read_split(path_or_index):
    path = path_or_index
    if isinstance(path_or_index, int):
        path = SPLITS_URL.format(path_or_index)
    if str(path).startswith("http"):
        text = requests.get(path, timeout=60).text
        rows = list(csv.reader(text.splitlines()))
    else:
        with open(path, newline="") as f:
            rows = list(csv.reader(f))
    return [(r[0], r[1]) for r in rows[1:] if len(r) >= 2]


def index_images(folder):
    """Map file stem -> path for every image under `folder`."""
    index = {}
    for dirpath, _, files in os.walk(folder):
        for name in files:
            if name.lower().endswith((".jpg", ".jpeg", ".png")):
                index[os.path.splitext(name)[0]] = os.path.join(dirpath, name)
    return index


def read_boxes(metadata_csv):
    """Return {stem: (x1, y1, x2, y2)} from Kvasir-Capsule's metadata file, if it has boxes."""
    if not metadata_csv or not os.path.exists(metadata_csv):
        return {}
    with open(metadata_csv, newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        delim = ";" if sample.count(";") > sample.count(",") else ","
        reader = csv.DictReader(f, delimiter=delim)
        boxes = {}
        for row in reader:
            row = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
            name = row.get("filename") or row.get("file") or ""
            xs = [row[k] for k in row if k.startswith("x") and k[1:].isdigit() and row[k]]
            ys = [row[k] for k in row if k.startswith("y") and k[1:].isdigit() and row[k]]
            try:
                xs, ys = [float(v) for v in xs], [float(v) for v in ys]
            except ValueError:
                continue
            if name and len(xs) >= 2 and len(ys) >= 2:
                boxes[os.path.splitext(os.path.basename(name))[0]] = (min(xs), min(ys), max(xs), max(ys))
        return boxes

"""Build notebooks/capsule_report_xai.ipynb: a self-contained Colab notebook that writes the
package files, downloads Kvasir-Capsule from OSF and runs the study."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ["__init__", "kb", "faithfulness", "report", "metrics", "xai", "data", "pipeline"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}


cells = [
    md("# Explainable capsule endoscopy findings and evidence-grounded reports\n\n"
       "Fine-tunes an image model on the official Kvasir-Capsule splits, explains its predictions with "
       "Grad-CAM (scored against clinicians' boxes), writes one report per study from the evidence, "
       "checks reports for unsupported or missing findings, and compares with BiomedCLIP.\n\n"
       "Data: Kvasir-Capsule (Smedsrud et al., *Scientific Data* 8:142, 2021), free for research and "
       "education, downloaded at run time. Runtime: GPU (T4 or better), about one hour."),
    code("!nvidia-smi -L\n!pip -q install timm open_clip_torch\n!mkdir -p capsule_xai results"),
]
for m in MODULES:
    src = (ROOT / "capsule_xai" / f"{m}.py").read_text()
    cells.append(code(f"%%writefile capsule_xai/{m}.py\n" + src))
cells += [
    md("## 1. Download the 11 classes used by the official splits, and the box metadata"),
    code("import time\nfrom capsule_xai.data import fetch_labelled_images\nt = time.time()\n"
         "img_dir, meta = fetch_labelled_images('/content/kc')\n"
         "print(f'downloaded in {(time.time() - t) / 60:.1f} min')\n"
         "!du -sh /content/kc/images\n!find /content/kc/images -type f | wc -l\n!head -3 /content/kc/metadata.csv"),
    md("## 2. Train on split 0, test on split 1; explain; write and check reports; compare with BiomedCLIP"),
    code("!python -m capsule_xai.pipeline --images /content/kc/images --metadata /content/kc/metadata.csv "
         "--train-split 0 --epochs 4 --out /content/results"),
    md("## 3. Optional: the other fold (classification only)"),
    code("!python -m capsule_xai.pipeline --images /content/kc/images --train-split 1 --epochs 4 "
         "--skip-xai --llm-studies 0 --skip-vlm --out /content/results_fold_b"),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = ROOT / "notebooks" / "capsule_report_xai.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1))
print(out, len(cells), "cells")

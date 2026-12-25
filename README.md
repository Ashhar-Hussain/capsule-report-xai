# Explainable capsule endoscopy findings and evidence-grounded reports

[![CI](https://github.com/Ashhar-Hussain/capsule-report-xai/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashhar-Hussain/capsule-report-xai/actions/workflows/ci.yml)

Can a capsule endoscopy report be trusted sentence by sentence? This study fine-tunes an image model on
the official patient-level splits of Kvasir-Capsule, checks its Grad-CAM explanations against
clinicians' bounding boxes, writes one report per study from the frame-level evidence, and checks every
report for findings it states without evidence, leaves out or contradicts. It also compares a general
medical vision-language model (BiomedCLIP), zero-shot and with a linear probe.

Research prototype, not for clinical use.

## Results (official two-fold, patient-level split)

![Grad-CAM pointing against chance, and study reports checked against the evidence](assets/summary.png)

Fold A trains on split 0 (23,061 frames) and tests on split 1 (24,100); fold B is the reverse. Test frames
always come from other patients' videos. ConvNeXt-Tiny, 4 epochs, one T4 GPU (about 7.5 minutes of training per fold).
Explanations, the language model and the VLM comparison were run on fold A only.

| Question | Result |
|---|---|
| Frame-level classification, fold A (11 classes) | accuracy 73.9% (always predicting "normal": 76.7%); macro-F1 **0.231** (95% CI 0.218 to 0.244); balanced accuracy 0.270; MCC 0.400 |
| Frame-level classification, fold B | accuracy 74.2% (always "normal": 68.7%); macro-F1 **0.302** (95% CI 0.292 to 0.311); balanced accuracy 0.285; MCC 0.442. Mean macro-F1 over both folds: **0.266** |
| Do the explanations point at the lesion? | Grad-CAM peak inside the clinicians' box for **55.7%** of correctly classified abnormal frames (n = 97; 27.5% by chance); for small lesions, **35%** against 5% by chance (n = 57) |
| Do the study reports find the right things? | fold A, 25 studies: study-level precision 0.62, recall 0.83, F1 **0.71**; fold B, 25 studies: precision 0.54, recall 0.86, F1 **0.66**; landmarks (ileocecal valve, pylorus) F1 0.90 to 0.94 |
| Are the reports faithful to the evidence? | template: 25 of 25 in both folds; Qwen2.5-1.5B-Instruct: **24 of 25** (one unsupported finding); after verify-and-repair: **25 of 25** |
| Does a medical VLM help? (1,472 class-balanced frames) | BiomedCLIP zero-shot macro-F1 0.256; linear probe 0.209; fine-tuned ConvNeXt 0.232 |

## What failed

1. **High accuracy, little use.** In fold A, accuracy sits below the "always normal" baseline, and rare
   findings are mostly missed: fresh blood had 22 training images and was found in 1 of 424 test frames;
   305 of them were called "ileocecal valve".
2. **Faithful is not the same as correct.** In fold B, with 424 blood images to learn from, all 418 test
   frames called fresh blood were wrong (410 were ileocecal valve), and the 22 real blood frames were all
   called pylorus. The reports still repeated the claim faithfully, e.g. "Fresh blood in 399 frames ... peak
   confidence 0.97". Blood and ileocecal valve are confused in both directions, which points to
   video-specific shortcuts; per-video error analysis and calibration come before any report.
3. **Ulcer versus erosion.** 410 of 582 ulcers were predicted as erosion, two clinically adjacent
   mucosal breaks.
4. **Poor views look like the colon.** 1,383 of 1,787 "reduced mucosal view" frames were called
   "ileocecal valve", where debris is common.
5. **The checker only checks findings.** The language model read a confidence of 0.71 as "70.7% of
   frames", placed an erosion "on the ileocecal valve" and added "the patient's condition appears
   stable". None of these is a wrong finding, so none was caught. Checking numbers, locations and
   recommendations claim by claim is the next step.
6. **Frame-level intervals are optimistic**, because frames of one video are correlated; study-level
   results are reported separately.

## Next steps

Per-video error analysis and calibration; temporal models over whole videos; a hierarchy or
cost-sensitive loss for ulcer and erosion; claim-level verification of numbers, locations and advice;
grounding reports in a capsule endoscopy terminology.

## How it works

- `capsule_xai/kb.py`: the 11 classes, report terms, synonyms, urgency and short notes.
- `capsule_xai/xai.py`: Grad-CAM for timm models; pointing game and energy inside the box.
- `capsule_xai/report.py`: study evidence (frames, peak confidence, attention region), template report,
  language-model prompt, verify-and-repair, study-level scores.
- `capsule_xai/faithfulness.py`: finds affirmed and negated mentions and compares them with the evidence.
- `capsule_xai/pipeline.py`: the whole run; `notebooks/capsule_report_xai.ipynb` runs both folds on Colab.
- `tests/`: 12 tests, including an end-to-end run on synthetic frames (`pytest -q`).

## Run it

```bash
pip install -r requirements.txt
pytest -q                       # 12 tests on synthetic frames, no downloads
python -m capsule_xai.pipeline --images <image folder> --metadata <metadata.csv> --train-split 0 --out results
```

Or open `notebooks/capsule_report_xai.ipynb` in Colab with a GPU runtime: it downloads the data, runs
both folds and prints the results.

## Data

Kvasir-Capsule: Smedsrud et al., *Scientific Data* 8, 142 (2021), doi:10.1038/s41597-021-00920-z,
released by its authors under CC BY 4.0. It is downloaded at run time from OSF and not redistributed
here. Official splits from github.com/simula/kvasir-capsule.

## License

Code: MIT (see LICENSE). The dataset and the pretrained models keep their own licences.

Author: Ashhar Hussain

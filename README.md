# Explainable capsule endoscopy findings and evidence-grounded reports

Can a capsule endoscopy report be trusted sentence by sentence? This study fine-tunes an image model on
the official patient-level splits of Kvasir-Capsule, checks its Grad-CAM explanations against
clinicians' bounding boxes, writes one report per study from the frame-level evidence, and checks every
report for findings it states without evidence, leaves out or contradicts. It also compares a general
medical vision-language model (BiomedCLIP), zero-shot and with a linear probe.

Research prototype, not for clinical use.

## Results (train on split 0, test on split 1)

23,061 training frames and 24,100 test frames, from different patients' videos. ConvNeXt-Tiny, 4 epochs,
one T4 GPU (7.5 minutes of training).

| Question | Result |
|---|---|
| Frame-level classification (11 classes) | accuracy 73.9% (always predicting "normal": 76.7%); macro-F1 **0.231** (95% CI 0.218 to 0.244); balanced accuracy 0.270; MCC 0.400 |
| Do the explanations point at the lesion? | Grad-CAM peak inside the clinicians' box for **55.7%** of correctly classified abnormal frames (n = 97; 27.5% by chance); for small lesions, **35%** against 5% by chance (n = 57) |
| Do the study reports find the right things? | 25 studies; study-level precision 0.62, recall 0.83, F1 **0.71**; ileocecal valve F1 0.90, pylorus F1 0.94 |
| Are the reports faithful to the evidence? | template: 25 of 25; Qwen2.5-1.5B-Instruct: **24 of 25** (one unsupported finding); after verify-and-repair: **25 of 25** |
| Does a medical VLM help? (1,472 class-balanced frames) | BiomedCLIP zero-shot macro-F1 0.256; linear probe 0.209; fine-tuned ConvNeXt 0.232 |

## What failed

1. **High accuracy, little use.** Accuracy sits below the "always normal" baseline, and rare findings
   are mostly missed: fresh blood had 22 training images and was found in 1 of 424 test frames; 305 of
   them were called "ileocecal valve".
2. **Ulcer versus erosion.** 410 of 582 ulcers were predicted as erosion, two clinically adjacent
   mucosal breaks.
3. **Poor views look like the colon.** 1,383 of 1,787 "reduced mucosal view" frames were called
   "ileocecal valve", where debris is common.
4. **The checker only checks findings.** The language model read a confidence of 0.71 as "70.7% of
   frames", placed an erosion "on the ileocecal valve" and added "the patient's condition appears
   stable". None of these is a wrong finding, so none was caught. Checking numbers, locations and
   recommendations claim by claim is the next step.
5. **Frame-level intervals are optimistic**, because frames of one video are correlated; study-level
   results are reported separately.

## Next steps

Temporal models over whole videos; a hierarchy or cost-sensitive loss for ulcer and erosion;
claim-level verification of numbers, locations and advice; grounding reports in a capsule endoscopy
terminology; the reverse fold (split 1 to split 0).

## How it works

- `capsule_xai/kb.py`: the 11 classes, report terms, synonyms, urgency and short notes.
- `capsule_xai/xai.py`: Grad-CAM for timm models; pointing game and energy inside the box.
- `capsule_xai/report.py`: study evidence (frames, peak confidence, attention region), template report,
  language-model prompt, verify-and-repair, study-level scores.
- `capsule_xai/faithfulness.py`: finds affirmed and negated mentions and compares them with the evidence.
- `capsule_xai/pipeline.py`: the whole run; `notebooks/capsule_report_xai.ipynb` runs it on Colab.
- `tests/`: 12 tests, including an end-to-end run on synthetic frames (`pytest -q`).

## Data

Kvasir-Capsule: Smedsrud et al., *Scientific Data* 8, 142 (2021), doi:10.1038/s41597-021-00920-z.
Free for research and education; downloaded at run time from OSF and not redistributed here. Official
splits from github.com/simula/kvasir-capsule.

Author: Ashhar Hussain

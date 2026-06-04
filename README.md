# TWiST — Temporal Weakly-Supervised Triplet Recognition in Surgical Videos

**Recognizing surgical action triplets ⟨instrument, action, target⟩ in laparoscopy video — and localizing the instruments — without ever using a single bounding-box label.**

📄 Paper (AAAI-26 Student Abstract): [PDF](https://drive.google.com/file/d/1WSqRObn8RoUcz2CFw9qKSGOn6mluJPPu/view?usp=drive_link) · Dataset: [CholecT45](https://github.com/CAMMA-public/cholect45)

---

## TL;DR

The goal in surgical-video understanding is to read each frame as an action triplet — *which instrument is doing what to which anatomy* (e.g. `⟨grasper, retract, gallbladder⟩`) — and ideally to localize the instrument with a box. Box annotation needs expert time and barely exists. Prior weakly-supervised methods avoid boxes but ignore temporal context; prior temporal methods ignore localization. TWiST does both in a three-stage pipeline:

1. **Module 1 — weak localization.** Predict per-frame instrument *counts* (6 classes) as a multi-output regression (ResNet-50 + regression head, MSE loss) — trained on class-level labels only. Run Grad-CAM on the last ResNet bottleneck to turn that into **pseudo bounding boxes**. No box labels used anywhere.
2. **Module 2 — temporal triplet detector.** A fine-tuned ResNet-50 extracts per-frame features; **two multi-head attention layers** model temporal dependencies across 5 consecutive frames. Three branches predict instrument (6), action (10) and target (15) logits, which are concatenated with image features and fed to a triplet branch (100 classes). Trained with a class-weighted binary cross-entropy loss for the long tail.
3. **Module 3 — merging & grounding.** Links each detected instrument box to its top-ranked triplet, outputting final `⟨instrument, action, target, box⟩` annotations (absent → zero prob, coords −1).

## Results

CholecT45 subset (10 train videos / 5 test, 1 fps → 17,651 train + 10,375 test frames), trained on 2× T4 GPUs. Metrics: mAP and mRec for instrument (`i`) and full triplet (`ivt`), plus triplet precision.

| Method | mAP_i | mRec_i | mAP_ivt | mRec_ivt | mPre_ivt |
|--------|:-----:|:------:|:-------:|:--------:|:--------:|
| RDV-Det | 3.00 | 8.20 | 0.24 | 0.86 | 1.59 |
| DualMFFNet | 4.57 | 6.66 | 0.36 | 0.73 | 2.29 |
| IF-Net | 0.70 | 3.60 | 0.22 | 0.92 | – |
| Atom-TKD | 0.90 | 2.40 | 0.15 | 0.32 | – |
| MTTT \* | 10.98 | 21.15 | 1.47 | 3.65 | 7.18 |
| SurgeNet \* | 10.80 | 19.60 | 1.30 | 3.90 | – |
| **TWiST (ours)** | **12.07** | 19.15 | **1.74** | 3.14 | **7.92** |
| TWiST — 1 attention layer | 5.52 | 9.50 | 0.59 | 1.49 | 4.31 |
| TWiST — no attention | 4.91 | 9.15 | 0.54 | 1.35 | 3.02 |

\* trained on **external** CholecT datasets. **Bold = overall best.** TWiST beats every method that uses no external data, and tops even the externally-pretrained MTTT/SurgeNet on instrument mAP (12.07) and triplet mAP (1.74).

## Key findings

- **Weak supervision is the whole point.** Box annotation needs expert time; "which instruments are present" labels are cheap. Grad-CAM converts the cheap signal into localization.
- **Temporal attention is what wins.** The ablation is decisive: triplet mAP goes **0.54 (no attention) → 0.59 (1 layer) → 1.74 (2 layers)**. Reading a 5-frame window — not a single frame — is where the accuracy comes from.
- **Class imbalance is brutal.** Most triplets are rare, so the weighted BCE loss keeps common triplets from drowning out the tail.

## Repository structure

```
part1/                  # Module 1 — weak localization
├── dataset.py          #   CholecT loader (instrument-count labels)
├── train_model.py      #   ResNet-50 count-regression model
├── cams_train.py       #   Grad-CAM heatmaps, folder-wise
├── test_bboxes.py      #   Grad-CAM -> pseudo bounding boxes on test videos
└── utils.py
part2/                  # Module 2 — temporal triplet detector
├── dataset2.py         #   Sequence loader (seq_len = 5)
├── model.py            #   MultiBranchModel: ResNet-50 + 2 attention layers + 4 heads
├── train_2.py          #   Training loop + WeightedBCELoss
├── tool_probabilities.py
└── triplet_pred.py
merging/                # Module 3 — grounding boxes to triplets, per video
├── processor1.py
└── processor2.py
pipeline.py             # End-to-end driver: Module 1 -> CAMs/boxes -> Module 2 -> merge
supplementary_TWiST.pdf
```

## How to run

```bash
pip install -r requirements.txt
# Point dataset_dir in pipeline.py at your local CholecT download, then:
python pipeline.py
```

`pipeline.py` runs the full sequence end to end: train the count-regression model → extract Grad-CAM boxes → train the temporal triplet model → run the merging module. Weights and JSON predictions are written under `original_re/`.

> Train videos `{1,2,4,5,6,8,10,12,13,14}`, test videos `{92,96,103,110,111}` (set in `pipeline.py`).

## Notes & limitations

- No bounding-box ground truth is used anywhere; localization quality is upper-bounded by Grad-CAM attention quality.
- A subset of CholecT45 (10/5 videos) was used due to compute limits — full-dataset numbers would differ.
- Default epochs in `pipeline.py` are small for a quick end-to-end run; increase them to reproduce paper numbers.
- Paths assume a Lightning-Studio layout (`/teamspace/...`); edit `dataset_dir` for your machine.

## Citation

Danani, Bansal, Kapoor. *TWiST: Temporal Weakly-Supervised Triplets Recognition in Surgical Videos.* AAAI-26 Student Abstract.

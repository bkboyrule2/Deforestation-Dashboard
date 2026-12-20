---
title: Bi-Temporal Deforestation Dashboard
emoji: 🌲
colorFrom: green
colorTo: emerald
sdk: docker
app_port: 7860
short_description: Siamese ViT-B/16 & ResNet-50 forest-change segmentation dashboard
---

# Bi-Temporal Satellite Deforestation Detection

A deep learning system for pixel-level forest-cover loss detection comparing paired pre-change ($T_1$) and post-change ($T_2$) satellite observations of the same geographical location.

Developed as a Final-Year Project (CP2): **Application of Remote Sensing for Analysing Regional Deforestation and Reforestation Trends** *(focused in this proof-of-concept on bi-temporal binary deforestation segmentation).*

---

## Overview & Key Features

- **Architectures Compared:**
  - **Siamese ResNet-50** (`30,711,073` params): Shared-weight ResNet-50 feature pyramid encoder with multi-scale temporal difference fusion (`[F_A, F_B, |F_B - F_A|]`) and U-Net style decoder.
  - **Siamese ViT-Base/16** (`88,800,577` params): Shared-weight Vision Transformer encoder with patch-level temporal difference fusion and progressive convolutional upsampling decoder.
- **Imbalance-Aware Training:** Optimises compound `BCEWithDiceLoss` (`pos_weight = 15.0`, `dice_weight = 1.0`) to counter severe spatial class imbalance (<5% deforestation pixels per tile), selecting best checkpoints by **Validation Deforestation IoU**.
- **Explainability (RQ3):** Generates **Bi-Temporal Attention Rollout** differential heatmaps (`|R_B - R_A|`) for Siamese ViT-Base/16 alongside spatial mask overlays on Image B.
- **Interactive Dashboard & Batch Export:** Streamlit web application (`src/app_bitemporal.py`) supporting single-pair inspection, custom image pair uploads, and full-dataset batch analysis export to Excel (`.xlsx`).

---

## Benchmark Results (Held-Out Test Set, 33 Pairs)

Evaluated at probability threshold `0.50` across the **Forest-Change** test split (`results/eval_metrics_siamese_*.json`):

| Metric | Siamese ResNet-50 | Siamese ViT-Base/16 |
|---|---:|---:|
| **Parameters** | 30,711,073 | 88,800,577 |
| **Global Deforestation IoU** | 23.91% | **27.79%** |
| **Mean Pair IoU** | 20.37% | **22.03%** |
| **Global Dice / F1-Score** | 38.59% | **43.49%** |
| **Precision** | 25.46% | **30.57%** |
| **Recall** | **79.66%** | 75.37% |
| **Pixel Accuracy** | 88.90% | **91.43%** |
| **Orientation Robustness Mean IoU** *(0°, 90°, 180°, 270°, H/V flips)* | 24.12% (±0.62%) | **27.86% (±0.50%)** |

---

## Project Structure

```text
forestnet-project/
├── checkpoints/                  # Place downloaded .pt checkpoints here (see checkpoints/README.md)
├── configs/
│   ├── local_smoke_bitemporal.yaml
│   ├── local_train_resnet50.yaml
│   ├── local_train_vit.yaml
│   ├── hpc_bitemporal_resnet50.yaml
│   └── hpc_bitemporal_vit.yaml
├── jobs/
│   ├── README_HPC.md             # Linux GPU / HPC setup instructions
│   ├── run_hpc_bitemporal_resnet50.sh
│   └── run_hpc_bitemporal_vit.sh
├── notebooks/
│   └── HPC_BiTemporal_Training.ipynb
├── results/                      # Saved evaluation JSONs, training CSVs & loss/IoU curves
├── scripts/
│   ├── smoke_test_bitemporal.py  # Fast end-to-end sanity check
│   └── inspect_checkpoint.py     # Prints metadata & tensor summary of .pt files
├── src/
│   ├── app_bitemporal.py         # Streamlit dashboard + .xlsx dataset export
│   ├── dataset_bitemporal.py     # Paired DataLoader & synchronized geometric transforms
│   ├── evaluate_bitemporal.py    # Test-split & orientation robustness benchmark
│   ├── explain_bitemporal.py     # ViT Bi-Temporal Attention Rollout visualisations
│   ├── loss.py                   # SoftDiceLoss, BCEWithDiceLoss & segmentation metrics
│   ├── models_bitemporal.py      # SiameseResNet50ChangeDetector & SiameseViTChangeSegmenter
│   └── train_bitemporal.py       # Training loop, CSV logging & curve plotting
├── requirements.txt
└── README.md
```

---

## Dataset

This project uses the **Forest-Change** bi-temporal satellite benchmark:
- **Source:** [JimmyBrocko/Forest-Change (Hugging Face)](https://huggingface.co/datasets/JimmyBrocko/Forest-Change)
- **Reference Paper:** [ForestChat (MDPI Technologies, 2024)](https://www.mdpi.com/2227-7080/12/9/160)
- **Splits:** 334 paired observations — `train` (270), `val` (31), `test` (33)
- **Format:** Pre-change RGB (`A/`), post-change RGB (`B/`), and binary change mask (`label/`, `0` = no change, `255` = deforestation)

Download and extract `Forest-Change-dataset` either inside the repository root (`./Forest-Change-dataset`) or alongside it (`../Forest-Change-dataset`).

---

## Setup & Installation

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Run smoke test to verify pipeline
python scripts/smoke_test_bitemporal.py
```

### Pretrained Checkpoints

Download the best trained model weights from **GitHub Releases** into `checkpoints/`:
- `checkpoints/best_siamese_vit_b_16.pt` *(default in dashboard)*
- `checkpoints/best_siamese_resnet50.pt`

---

## Running the Dashboard

```powershell
streamlit run src/app_bitemporal.py
```

The dashboard lets you:
- Switch between **Siamese ViT-Base/16 (Best Model)** and **Siamese ResNet-50 (Best Model)**
- Inspect Forest-Change test pairs (with live IoU, Dice, Precision, Recall, and Ground Truth comparison) or upload custom before/after pairs
- View predicted deforestation overlays and ViT **Attention Rollout** differential heatmaps (`|Delta R|`)
- Run batch inference across an entire dataset folder and download a formatted **`.xlsx`** report (one row per image pair)

---

## Training & Evaluation Commands

```powershell
# Train Siamese ResNet-50 locally
python src/train_bitemporal.py --config configs/local_train_resnet50.yaml

# Train Siamese ViT-Base/16 locally
python src/train_bitemporal.py --config configs/local_train_vit.yaml

# Evaluate on held-out test set + orientation robustness
python src/evaluate_bitemporal.py --config configs/local_train_vit.yaml --checkpoint checkpoints/best_siamese_vit_b_16.pt --orientation_test

# Generate 5-panel Attention Rollout figure
python src/explain_bitemporal.py --config configs/local_train_vit.yaml --checkpoint checkpoints/best_siamese_vit_b_16.pt --index 0
```

# ForestNet — Forest Loss Driver Classification

A CP2 project using deep learning to classify the drivers of forest loss in Borneo using the ForestNet satellite imagery dataset.

## Project Structure

```
forestnet-project/
├── configs/
│   ├── local_smoke.yaml        # CPU smoke-test (32 samples, 3 epochs)
│   ├── hpc_resnet50.yaml       # Full ResNet-50 training on HPC
│   ├── hpc_efficientnet.yaml   # Full EfficientNet-B2 training on HPC
│   └── hpc_vit.yaml            # Full ViT-B/16 training on HPC
├── data/                       # Symlinks or pointers to dataset (not stored here)
├── notebooks/                  # Exploratory notebooks
├── src/
│   ├── dataset.py              # ForestNetDataset class
│   ├── models.py               # ResNet50 / EfficientNet / ViT wrappers
│   ├── train.py                # Training loop
│   ├── evaluate.py             # Test-set evaluation & metrics
│   └── explain.py              # GradCAM / Integrated Gradients
├── scripts/
│   └── smoke_test.py           # Quick local sanity check
├── jobs/                       # HPC SLURM / PBS job scripts (to be added)
├── tests/                      # Unit tests (to be added)
├── checkpoints/                # Saved model weights (git-ignored)
├── results/                    # Evaluation outputs (git-ignored)
├── requirements.txt
└── README.md
```

## Dataset

**ForestNet** — satellite imagery dataset for classifying drivers of forest loss in Borneo.

| Split | Location |
|-------|----------|
| `train.csv` | `deep/downloads/ForestNetDataset/train.csv` |
| `val.csv`   | `deep/downloads/ForestNetDataset/val.csv`   |
| `test.csv`  | `deep/downloads/ForestNetDataset/test.csv`  |

Each example folder contains:
- `images/visible/composite.png` — RGB Landsat composite
- `images/infrared/composite.npy` — Multi-band infrared composite
- `auxiliary/` — GFC, NCEP climate, SRTM elevation, OSM, peat data
- `forest_loss_region.pkl` — polygon mask

**Target classes (merged_label, 7 classes):**
Plantation, Smallholder agriculture, Grassland shrubland, Other, Mining, Fish pond, Secondary forest

## Setup

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Run smoke test to verify everything works
python scripts/smoke_test.py
```

## Local Development (CPU)

```powershell
# Quick 3-epoch run on 32 samples — completes in a few minutes on CPU
python src/train.py --config configs/local_smoke.yaml

# Evaluate
python src/evaluate.py --config configs/local_smoke.yaml \
    --checkpoint checkpoints/best_resnet50.pt

# Explainability
python src/explain.py --config configs/local_smoke.yaml \
    --checkpoint checkpoints/best_resnet50.pt \
    --method gradcam --index 0
```

## HPC Training

1. Upload the project folder to your HPC home directory
2. Upload the dataset to `/home/user/22071153/Downloads/ForestNetDataset`
3. Create a conda/venv environment on the HPC with the same `requirements.txt`
4. Run training with a GPU config:

```bash
python src/train.py --config configs/hpc_resnet50.yaml
```

> **Note:** Windows `.venv` folders are **not portable** to the HPC (Linux). Always recreate the environment natively on the HPC.

## HPC Notes

- Access via browser (works on any Malaysian ISP)
- RM 2,000 credit (undergraduate)
- GPU hierarchy: T4 → A10g → L4 → L40s → RTX Pro
- 25 GB storage; 10 GB upload / 1 GB download limit
- Use `module load miniconda` in shell access to set up environment
- Charges start once session is `running`

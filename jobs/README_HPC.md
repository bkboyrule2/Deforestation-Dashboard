# Sunway HPC Deployment Guide (Bi-Temporal Deforestation Detection)

This guide documents how to run training and evaluation on a Linux GPU cluster (e.g., Sunway HPC with NVIDIA T4 or L4 GPUs).

---

## 1. Resource & Pre-Flight Guidelines

- **Recommended GPU:** **T4** or **L4** (sufficient for Siamese ViT-Base/16 with `batch_size: 8`).
- **Pre-Flight Check:** Always verify data loading, forward passes, and loss computation locally before launching a GPU session:
  ```powershell
  python scripts/smoke_test_bitemporal.py
  ```

---

## 2. Setting Up the Linux Environment

1. Launch a Terminal or Interactive JupyterLab session with a **T4/L4 GPU**.
2. Create a Linux Conda environment and install dependencies:
   ```bash
   module load miniconda
   conda create -n forest-change python=3.10 -y
   conda activate forest-change

   # Install PyTorch with CUDA support
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

   # Install project requirements
   pip install -r requirements.txt
   ```
   > **Note:** Local Windows `.venv` folders are not portable to Linux HPC nodes. Always recreate the environment natively on the cluster.

---

## 3. Preparing Code & Dataset

1. Clone this repository onto the HPC node (or upload the source archive excluding `.venv` and `.git`).
2. Download and extract `Forest-Change-dataset.zip` (~23.5 MB) to `./Forest-Change-dataset` (or pass `--data_dir /path/to/Forest-Change-dataset`).

---

## 4. Running Training & Evaluation Jobs

```bash
# Train, evaluate & test orientation robustness for Siamese ResNet-50:
bash jobs/run_hpc_bitemporal_resnet50.sh

# Train, evaluate, test orientation robustness & generate Attention Rollout for Siamese ViT-Base/16:
bash jobs/run_hpc_bitemporal_vit.sh
```

Alternatively, open and run `notebooks/HPC_BiTemporal_Training.ipynb` cell-by-cell in JupyterLab.

---

## 5. Collecting Outputs

After training completes, transfer the saved checkpoints and evaluation outputs back to your local machine:
- `checkpoints/best_siamese_vit_b_16.pt`
- `checkpoints/best_siamese_resnet50.pt`
- `results/*.json`, `results/*.csv`, and `results/*.png`

Launch the local Streamlit dashboard to inspect predictions, Attention Rollout maps, and `.xlsx` dataset exports:
```powershell
streamlit run src/app_bitemporal.py
```

#!/bin/bash
# ==============================================================================
# Sunway HPC Training Script — Siamese ViT-Base/16 Change Segmenter
# Target: gpu-2c-l4-1g (NVIDIA L4 GPU)
# Usage:
#   bash jobs/run_hpc_bitemporal_vit.sh
# ==============================================================================

set -e

echo "=== [1/4] Environment & GPU Check ==="
nvidia-smi || echo "Warning: nvidia-smi not detected"
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

echo "=== [2/4] Training Siamese ViT-Base/16 Change Segmenter (30 Epochs) ==="
python src/train_bitemporal.py --config configs/hpc_bitemporal_vit.yaml

echo "=== [3/4] Evaluating on Held-Out Test Split & Orientation Test (RQ1, RQ2) ==="
python src/evaluate_bitemporal.py \
    --config configs/hpc_bitemporal_vit.yaml \
    --checkpoint checkpoints/best_siamese_vit_b_16.pt \
    --orientation_test

echo "=== [4/4] Generating Bi-Temporal Attention Rollout Visualizations (RQ3) ==="
python src/explain_bitemporal.py \
    --config configs/hpc_bitemporal_vit.yaml \
    --checkpoint checkpoints/best_siamese_vit_b_16.pt \
    --index 0

echo "=== Siamese ViT-B/16 Job Complete! ==="
ls -lh checkpoints/best_siamese_vit_b_16.pt
ls -lh results/

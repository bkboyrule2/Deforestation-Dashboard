#!/bin/bash
# ==============================================================================
# Sunway HPC Training Script — Siamese ResNet-50 Change Detector
# Target: gpu-2c-l4-1g (NVIDIA L4 GPU)
# Usage:
#   bash jobs/run_hpc_bitemporal_resnet50.sh
# ==============================================================================

set -e

echo "=== [1/3] Environment & GPU Check ==="
nvidia-smi || echo "Warning: nvidia-smi not detected"
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

echo "=== [2/3] Training Siamese ResNet-50 Change Detector (30 Epochs) ==="
python src/train_bitemporal.py --config configs/hpc_bitemporal_resnet50.yaml

echo "=== [3/3] Evaluating on Held-Out Test Split & Orientation Test (RQ1, RQ2) ==="
python src/evaluate_bitemporal.py \
    --config configs/hpc_bitemporal_resnet50.yaml \
    --checkpoint checkpoints/best_siamese_resnet50.pt \
    --orientation_test

echo "=== Siamese ResNet-50 Job Complete! ==="
ls -lh checkpoints/best_siamese_resnet50.pt
ls -lh results/

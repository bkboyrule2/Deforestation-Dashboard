#!/usr/bin/env python
"""
scripts/smoke_test_bitemporal.py
--------------------------------
Quick local sanity check for the Bi-Temporal Forest Change Detection pipeline (< 45 seconds on CPU).

Verifies:
  1. ForestChangeDataset loading & synchronized geometric augmentations.
  2. Batch data loading.
  3. Siamese ResNet-50 forward pass -> binary change logits (B, 1, 224, 224).
  4. Siamese ViT-Base/16 forward pass -> binary change logits + Attention Rollout differential (|Delta R|).
  5. BCEWithDiceLoss backward optimization step.
  6. Segmentation metric computation (IoU, Dice, Precision, Recall).
"""

import os
import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from dataset_bitemporal import ForestChangeDataset
from models_bitemporal import SiameseResNet50ChangeDetector, SiameseViTChangeSegmenter
from loss import BCEWithDiceLoss, compute_segmentation_metrics
from explain_bitemporal import compute_bitemporal_attention_difference

_repo_root = Path(__file__).resolve().parent.parent
_dataset_candidates = [
    _repo_root / "Forest-Change-dataset",
    _repo_root.parent / "Forest-Change-dataset",
]
DATASET_ROOT = str(next((p for p in _dataset_candidates if p.exists()), _dataset_candidates[-1]))
IMG_SIZE = 224
BATCH_SIZE = 2


def header(title: str):
    print(f"\n{'=' * 65}")
    print(f"  {title}")
    print("=" * 65)


def main():
    header("1. Bi-Temporal Dataset Loading & Integrity")
    for split in ("train", "val", "test"):
        ds = ForestChangeDataset(DATASET_ROOT, split=split, img_size=IMG_SIZE, max_samples=4)
        sample = ds[0]
        deforest_pct = sample["mask"].sum().item() / sample["mask"].numel() * 100
        print(f"  [{split:5s}] Pairs={len(ds)} | ImgA={tuple(sample['image_A'].shape)} | "
              f"ImgB={tuple(sample['image_B'].shape)} | Mask={tuple(sample['mask'].shape)} | Deforest%={deforest_pct:.2f}%")
        assert sample["image_A"].shape == (3, IMG_SIZE, IMG_SIZE)
        assert sample["image_B"].shape == (3, IMG_SIZE, IMG_SIZE)
        assert sample["mask"].shape == (1, IMG_SIZE, IMG_SIZE)

    header("2. DataLoader & Batch Processing")
    train_ds = ForestChangeDataset(DATASET_ROOT, split="train", img_size=IMG_SIZE, max_samples=4)
    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    batch = next(iter(loader))
    print(f"  Batch A : {tuple(batch['image_A'].shape)}")
    print(f"  Batch B : {tuple(batch['image_B'].shape)}")
    print(f"  Batch Y : {tuple(batch['mask'].shape)}")

    header("3. Siamese ResNet-50 Forward Pass")
    res_model = SiameseResNet50ChangeDetector(pretrained=False)
    res_model.eval()
    with torch.no_grad():
        out_res = res_model(batch["image_A"], batch["image_B"])
    print(f"  ResNet-50 output: {tuple(out_res.shape)}  (Expected: ({BATCH_SIZE}, 1, {IMG_SIZE}, {IMG_SIZE}))")
    assert out_res.shape == (BATCH_SIZE, 1, IMG_SIZE, IMG_SIZE)

    header("4. Siamese ViT-Base/16 Forward Pass & Bi-Temporal Attention Rollout")
    vit_model = SiameseViTChangeSegmenter(pretrained=False)
    vit_model.eval()
    with torch.no_grad():
        out_vit, attn_a, attn_b = vit_model.forward_with_attention(batch["image_A"], batch["image_B"])
        diff_heatmap, _, _ = compute_bitemporal_attention_difference(attn_a, attn_b)
    print(f"  ViT-B/16 output : {tuple(out_vit.shape)}  (Expected: ({BATCH_SIZE}, 1, {IMG_SIZE}, {IMG_SIZE}))")
    print(f"  Attention Shift Heatmap: {diff_heatmap.shape}  | Min={diff_heatmap.min():.2f}, Max={diff_heatmap.max():.2f}")
    assert out_vit.shape == (BATCH_SIZE, 1, IMG_SIZE, IMG_SIZE)
    assert diff_heatmap.shape == (IMG_SIZE, IMG_SIZE)
    print("  [OK] Bi-Temporal Attention Rollout computed successfully!")

    header("5. Compound BCEWithDiceLoss & Backward Optimization Step")
    vit_model.train()
    optimizer = torch.optim.Adam(vit_model.parameters(), lr=1e-4)
    criterion = BCEWithDiceLoss(pos_weight=10.0, dice_weight=1.0)

    logits = vit_model(batch["image_A"], batch["image_B"])
    loss = criterion(logits, batch["mask"])
    loss.backward()
    optimizer.step()
    print(f"  BCEWithDiceLoss = {loss.item():.4f}  OK")

    header("6. Segmentation Metrics Check")
    metrics = compute_segmentation_metrics(logits, batch["mask"])
    print(f"  Metrics on random batch: IoU={metrics['iou']*100:.2f}% | Dice={metrics['dice']*100:.2f}% | PixelAcc={metrics['pixel_acc']*100:.2f}%")

    print("\n" + "=" * 65)
    print("  ALL BI-TEMPORAL SMOKE CHECKS PASSED - PIPELINE READY!")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()

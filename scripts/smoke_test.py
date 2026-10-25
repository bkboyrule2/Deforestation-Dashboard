#!/usr/bin/env python
"""
scripts/smoke_test.py
---------------------
Quick end-to-end sanity check that runs without a GPU and completes in < 2 minutes.
Run this after setting up your virtual environment to confirm everything works.

Usage:
    python scripts/smoke_test.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from dataset import ForestNetDataset, IDX_TO_MERGED_LABEL, NUM_CLASSES
from models  import ForestNetClassifier

import torch
from torch.utils.data import DataLoader

DATASET_ROOT = r"c:\Users\johan\Documents\Sunway stuff\Sem 8\CP2\deep\downloads\ForestNetDataset"
MAX_SAMPLES  = 16
BATCH_SIZE   = 4
IMG_SIZE     = 224

def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)

# ------------------------------------------------------------------
section("1. Dataset loading")
for split in ("train", "val", "test"):
    ds = ForestNetDataset(DATASET_ROOT, split=split, max_samples=MAX_SAMPLES, img_size=IMG_SIZE)
    s  = ds[0]
    print(f"  [{split:5s}] len={len(ds)} | image={tuple(s['image'].shape)} "
          f"| label={s['label'].item()} ({IDX_TO_MERGED_LABEL[s['label'].item()]})")

# ------------------------------------------------------------------
section("2. DataLoader")
train_ds  = ForestNetDataset(DATASET_ROOT, "train", max_samples=MAX_SAMPLES)
loader    = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
batch     = next(iter(loader))
print(f"  Batch images : {tuple(batch['image'].shape)}")
print(f"  Batch labels : {batch['label'].tolist()}")

# ------------------------------------------------------------------
section("3. Forward pass — all backbones (no pretrained weights for speed)")
device = torch.device("cpu")
for backbone in ("resnet50", "efficientnet_b2", "vit_b_16"):
    model  = ForestNetClassifier(backbone_name=backbone, pretrained=False, num_classes=NUM_CLASSES)
    model.eval()
    x      = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        out = model(x)
    print(f"  [{backbone}] output: {tuple(out.shape)}")

# ------------------------------------------------------------------
section("4. Loss backward pass")
model = ForestNetClassifier("resnet50", pretrained=False)
model.train()
opt   = torch.optim.Adam(model.parameters(), lr=1e-4)
x     = batch["image"]
y     = batch["label"]
loss  = torch.nn.CrossEntropyLoss()(model(x), y)
loss.backward()
opt.step()
print(f"  Loss = {loss.item():.4f}  ✓")

# ------------------------------------------------------------------
print("\n" + "="*60)
print("  ALL CHECKS PASSED — environment is ready.")
print("="*60 + "\n")

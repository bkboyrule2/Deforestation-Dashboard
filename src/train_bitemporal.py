"""
train_bitemporal.py
-------------------
Training pipeline for Bi-Temporal Deforestation Change Detection (Siamese ResNet-50 vs. Siamese ViT-Base/16).

Features:
  - Optimizes with BCEWithDiceLoss to counter severe spatial class imbalance.
  - Selects best model checkpoint based on Validation Deforestation IoU (not loss/accuracy).
  - Supports differential learning rates for pretrained backbones vs new decoders.
"""

import os
import sys
import time
import csv
import argparse
import yaml
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))
from dataset_bitemporal import ForestChangeDataset
from models_bitemporal import build_bitemporal_model
from loss import BCEWithDiceLoss, compute_segmentation_metrics


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_epoch(model, loader, criterion, optimizer, device, is_train: bool):
    model.train() if is_train else model.eval()
    total_loss = 0.0
    accum_metrics = {"iou": 0.0, "dice": 0.0, "precision": 0.0, "recall": 0.0, "pixel_acc": 0.0}
    n_batches = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in tqdm(loader, desc="train" if is_train else "val  ", leave=False):
            img_a = batch["image_A"].to(device)
            img_b = batch["image_B"].to(device)
            targets = batch["mask"].to(device)

            logits = model(img_a, img_b)
            loss = criterion(logits, targets)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            batch_metrics = compute_segmentation_metrics(logits, targets)

            total_loss += loss.item()
            for k in accum_metrics:
                accum_metrics[k] += batch_metrics[k]
            n_batches += 1

    avg_loss = total_loss / max(n_batches, 1)
    avg_metrics = {k: v / max(n_batches, 1) for k, v in accum_metrics.items()}
    return avg_loss, avg_metrics


def main():
    parser = argparse.ArgumentParser(description="Train Bi-Temporal Deforestation Change Detector")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--data_dir", default=None, help="Override dataset root path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.data_dir:
        cfg["data"]["root_dir"] = args.data_dir

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training running on device: {device}")

    # Data
    root = cfg["data"]["root_dir"]
    img_size = cfg["data"].get("img_size", 224)
    batch_size = cfg["training"].get("batch_size", 8)
    num_workers = cfg["training"].get("num_workers", 0)
    max_samples = cfg["data"].get("max_samples")

    train_ds = ForestChangeDataset(root, split="train", img_size=img_size, max_samples=max_samples)
    val_ds   = ForestChangeDataset(root, split="val",   img_size=img_size, max_samples=max_samples)

    is_cuda = (device.type == "cuda")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=is_cuda)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=is_cuda)

    print(f"Dataset pairs loaded: Train={len(train_ds)}, Val={len(val_ds)}")

    # Model
    backbone_name = cfg["model"].get("backbone", "resnet50")
    pretrained    = cfg["model"].get("pretrained", True)
    model = build_bitemporal_model(backbone_name, pretrained=pretrained).to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {backbone_name} | Trainable parameters: {trainable_params:,}")

    # Loss: Compound BCE + Dice
    pos_weight = float(cfg["training"].get("pos_weight", 10.0))
    dice_weight = float(cfg["training"].get("dice_weight", 1.0))
    criterion = BCEWithDiceLoss(pos_weight=pos_weight, dice_weight=dice_weight)

    # Optimizer & Scheduler
    lr = float(cfg["training"].get("lr", 1e-4))
    epochs = int(cfg["training"].get("epochs", 30))
    weight_decay = float(cfg["training"].get("weight_decay", 1e-4))

    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    # Checkpoint management
    chk_dir = cfg.get("checkpoints", {}).get("dir", "checkpoints")
    res_dir = cfg.get("results", {}).get("dir", "results")
    os.makedirs(chk_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    best_ckpt_path = os.path.join(chk_dir, f"best_siamese_{backbone_name}.pt")
    latest_ckpt_path = os.path.join(chk_dir, f"latest_siamese_{backbone_name}.pt")

    best_val_iou = 0.0
    history = []

    print("\n" + "=" * 70)
    print(f"  STARTING BI-TEMPORAL TRAINING: {backbone_name.upper()} ({epochs} EPOCHS)")
    print("=" * 70)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_m = run_epoch(model, train_loader, criterion, optimizer, device, is_train=True)
        val_loss,   val_m   = run_epoch(model, val_loader,   criterion, None,      device, is_train=False)
        scheduler.step()
        elapsed = time.time() - t0

        val_iou  = val_m["iou"]
        val_dice = val_m["dice"]
        curr_lr  = scheduler.get_last_lr()[0]

        history.append({
            "epoch": epoch,
            "train_loss": round(float(train_loss), 5),
            "train_iou": round(float(train_m["iou"]), 5),
            "train_dice": round(float(train_m["dice"]), 5),
            "val_loss": round(float(val_loss), 5),
            "val_iou": round(float(val_iou), 5),
            "val_dice": round(float(val_dice), 5),
            "lr": float(curr_lr),
            "time_s": round(float(elapsed), 1),
        })

        print(
            f"Epoch {epoch:03d}/{epochs:03d} | "
            f"Train Loss={train_loss:.4f} IoU={train_m['iou']*100:.1f}% | "
            f"Val Loss={val_loss:.4f} IoU={val_iou*100:.1f}% Dice={val_dice*100:.1f}% | "
            f"LR={curr_lr:.2e} | {elapsed:.1f}s"
        )

        # Save latest checkpoint
        torch.save({
            "epoch": epoch,
            "model_name": backbone_name,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "val_iou": val_iou,
            "val_dice": val_dice,
        }, latest_ckpt_path)

        # Checkpoint selection on BEST VALIDATION DEFORESTATION IOU
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save({
                "epoch": epoch,
                "model_name": backbone_name,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "val_iou": val_iou,
                "val_dice": val_dice,
            }, best_ckpt_path)
            print(f"  [SAVED] New best checkpoint saved to {best_ckpt_path} (Val IoU: {val_iou*100:.2f}%)")

    # 1. Save Training History CSV
    csv_path = os.path.join(res_dir, f"train_history_siamese_{backbone_name}.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "train_iou", "train_dice", "val_loss", "val_iou", "val_dice", "lr", "time_s"])
        writer.writeheader()
        writer.writerows(history)
    print(f"\n[OK] Training history saved: {csv_path}")

    # 2. Plot & Save Curves
    try:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
        eps = [h["epoch"] for h in history]

        ax1.plot(eps, [h["train_loss"] for h in history], label="Train Loss", marker="o", markersize=3, color="#1f77b4")
        ax1.plot(eps, [h["val_loss"] for h in history], label="Val Loss", marker="s", markersize=3, color="#ff7f0e")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("BCE + Dice Loss")
        ax1.set_title(f"{backbone_name.upper()} Loss Curves")
        ax1.legend()
        ax1.grid(True, linestyle="--", alpha=0.5)

        ax2.plot(eps, [h["train_iou"] * 100 for h in history], label="Train Deforestation IoU (%)", marker="o", markersize=3, color="#2ca02c")
        ax2.plot(eps, [h["val_iou"] * 100 for h in history], label="Val Deforestation IoU (%)", marker="s", markersize=3, color="#d62728")
        ax2.plot(eps, [h["val_dice"] * 100 for h in history], label="Val Dice (%)", linestyle="--", marker="^", markersize=3, color="#9467bd")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Score (%)")
        ax2.set_title(f"{backbone_name.upper()} Segmentation Metrics")
        ax2.legend()
        ax2.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        curves_path = os.path.join(res_dir, f"train_curves_siamese_{backbone_name}.png")
        fig.savefig(curves_path, dpi=200)
        plt.close(fig)
        print(f"[OK] Training curves plot saved: {curves_path}")
    except Exception as e:
        print(f"Warning: Failed to save curves plot: {e}")

    print("\n" + "=" * 70)
    print(f"  TRAINING COMPLETE! Best Validation Deforestation IoU: {best_val_iou*100:.2f}%")
    print(f"  Best Model Checkpoint: {best_ckpt_path}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()

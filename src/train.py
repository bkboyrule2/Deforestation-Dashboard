"""
train.py
--------
Training loop for the ForestNet classifier.

Usage (local CPU smoke-test):
    python train.py --config ../configs/local_smoke.yaml

Usage (HPC full run):
    python train.py --config ../configs/hpc_resnet50.yaml
"""

import os
import sys
import time
import argparse
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# Add src/ to path when running from scripts/ or jobs/
sys.path.insert(0, os.path.dirname(__file__))
from dataset import ForestNetDataset, get_transforms
from models import build_model


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def save_checkpoint(model, optimizer, epoch, metrics, path):
    torch.save({
        "epoch":     epoch,
        "state_dict": model.state_dict(),
        "optimizer":  optimizer.state_dict(),
        "metrics":    metrics,
    }, path)


def compute_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()


# ------------------------------------------------------------------
# One epoch
# ------------------------------------------------------------------
def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total_loss, total_acc, n_batches = 0.0, 0.0, 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in tqdm(loader, desc="train" if train else "val ", leave=False):
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            aux    = batch.get("auxiliary")
            if aux is not None:
                aux = aux.to(device)

            logits = model(images, aux)
            loss   = criterion(logits, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            total_acc  += compute_accuracy(logits, labels)
            n_batches  += 1

    return total_loss / n_batches, total_acc / n_batches


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main(cfg: dict):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---- Data ----
    root = cfg["data"]["root_dir"]
    train_ds = ForestNetDataset(
        root, split="train",
        use_infrared  = cfg["data"].get("use_infrared",  False),
        use_auxiliary = cfg["data"].get("use_auxiliary", False),
        img_size      = cfg["data"].get("img_size", 224),
        max_samples   = cfg["data"].get("max_samples"),   # None = all
    )
    val_ds = ForestNetDataset(
        root, split="val",
        use_infrared  = cfg["data"].get("use_infrared",  False),
        use_auxiliary = cfg["data"].get("use_auxiliary", False),
        img_size      = cfg["data"].get("img_size", 224),
        max_samples   = cfg["data"].get("max_samples"),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size  = cfg["training"]["batch_size"],
        shuffle     = True,
        num_workers = cfg["training"].get("num_workers", 0),
        pin_memory  = device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size  = cfg["training"]["batch_size"],
        shuffle     = False,
        num_workers = cfg["training"].get("num_workers", 0),
        pin_memory  = device.type == "cuda",
    )

    # ---- Model ----
    model = build_model(cfg["model"]).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    # ---- Optimizer & scheduler ----
    lr     = cfg["training"].get("lr", 1e-4)
    epochs = cfg["training"].get("epochs", 10)
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=cfg["training"].get("weight_decay", 1e-4)
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    # ---- Training loop ----
    os.makedirs(cfg["checkpoints"]["dir"], exist_ok=True)
    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss,   val_acc   = run_epoch(model, val_loader,   criterion, None,      device, train=False)
        scheduler.step()

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"Train loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"Val   loss={val_loss:.4f} acc={val_acc:.4f} | "
            f"LR={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s"
        )

        # Save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            ckpt_path = os.path.join(
                cfg["checkpoints"]["dir"],
                f"best_{cfg['model']['backbone']}.pt"
            )
            save_checkpoint(model, optimizer, epoch,
                            {"val_acc": val_acc, "val_loss": val_loss}, ckpt_path)
            print(f"  ✓ Saved best checkpoint (val_acc={val_acc:.4f})")

    print(f"\nTraining complete. Best val acc: {best_val_acc:.4f}")


# ------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ForestNet classifier")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    args = parser.parse_args()

    cfg = load_config(args.config)
    main(cfg)

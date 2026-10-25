"""
evaluate.py
-----------
Evaluate a saved checkpoint on the test set and print/save metrics.

Usage:
    python evaluate.py --config ../configs/local_smoke.yaml \
                       --checkpoint ../checkpoints/best_resnet50.pt
"""

import os
import sys
import argparse
import yaml
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
)

sys.path.insert(0, os.path.dirname(__file__))
from dataset import ForestNetDataset, IDX_TO_MERGED_LABEL, NUM_CLASSES
from models import build_model


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            images = batch["image"].to(device)
            labels = batch["label"]
            aux    = batch.get("auxiliary")
            if aux is not None:
                aux = aux.to(device)

            logits = model(images, aux)
            preds  = logits.argmax(dim=1).cpu()

            all_preds.append(preds)
            all_labels.append(labels)

    all_preds  = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    return all_preds, all_labels


def main(cfg: dict, checkpoint_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---- Data ----
    root = cfg["data"]["root_dir"]
    test_ds = ForestNetDataset(
        root, split="test",
        use_infrared  = cfg["data"].get("use_infrared",  False),
        use_auxiliary = cfg["data"].get("use_auxiliary", False),
        img_size      = cfg["data"].get("img_size", 224),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size  = cfg["training"]["batch_size"],
        shuffle     = False,
        num_workers = cfg["training"].get("num_workers", 0),
    )

    # ---- Model ----
    model = build_model(cfg["model"]).to(device)
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    print(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")

    # ---- Evaluate ----
    preds, labels = evaluate(model, test_loader, device)
    class_names   = [IDX_TO_MERGED_LABEL[i] for i in range(NUM_CLASSES)]

    bal_acc = balanced_accuracy_score(labels, preds)
    print(f"\nBalanced Accuracy: {bal_acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(labels, preds, target_names=class_names, digits=4))

    cm = confusion_matrix(labels, preds)
    print("Confusion Matrix:")
    print(cm)

    # ---- Save results ----
    os.makedirs(cfg.get("results", {}).get("dir", "../results"), exist_ok=True)
    results_path = os.path.join(
        cfg.get("results", {}).get("dir", "../results"),
        f"eval_{cfg['model']['backbone']}.json"
    )
    results = {
        "balanced_accuracy": float(bal_acc),
        "confusion_matrix":  cm.tolist(),
        "classification_report": classification_report(
            labels, preds, target_names=class_names, output_dict=True
        ),
    }
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",     required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    main(cfg, args.checkpoint)

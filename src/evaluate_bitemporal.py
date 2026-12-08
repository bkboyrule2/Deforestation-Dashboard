"""
evaluate_bitemporal.py
----------------------
Comprehensive evaluation module for Bi-Temporal Deforestation Change Detection.

Evaluates on the held-out test split (33 pairs):
  1. Segmentation Metrics:
     - Deforestation-Class IoU (Intersection over Union)
     - Dice Coefficient (F1-Score)
     - Precision & Recall
     - Pixel Confusion Matrix (TP, FP, FN, TN)
  2. Controlled Orientation Robustness Test (RQ2):
     - Evaluates changes across 0°, 90°, 180°, 270° rotations and H/V flips to quantify spatial invariance.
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

sys.path.insert(0, os.path.dirname(__file__))
from dataset_bitemporal import ForestChangeDataset
from models_bitemporal import build_bitemporal_model
from loss import compute_segmentation_metrics


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def evaluate_loader(model, loader, device, threshold: float = 0.5):
    """Runs evaluation over a DataLoader and aggregates pixel statistics."""
    model.eval()
    total_tp, total_fp, total_fn, total_tn = 0, 0, 0, 0
    pair_ious = []
    pair_dices = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            img_a = batch["image_A"].to(device)
            img_b = batch["image_B"].to(device)
            targets = batch["mask"].to(device)

            logits = model(img_a, img_b)
            probs = torch.sigmoid(logits)
            preds = (probs >= threshold).float()

            for i in range(preds.shape[0]):
                p_i = preds[i].view(-1)
                t_i = targets[i].view(-1)

                tp = (p_i * t_i).sum().item()
                fp = (p_i * (1.0 - t_i)).sum().item()
                fn = ((1.0 - p_i) * t_i).sum().item()
                tn = ((1.0 - p_i) * (1.0 - t_i)).sum().item()

                total_tp += tp
                total_fp += fp
                total_fn += fn
                total_tn += tn

                u = tp + fp + fn
                pair_iou = (tp + 1e-7) / (u + 1e-7) if u > 0 else 1.0
                pair_dice = (2.0 * tp + 1e-7) / (2.0 * tp + fp + fn + 1e-7)

                pair_ious.append(pair_iou)
                pair_dices.append(pair_dice)

    # Global dataset-level metrics
    global_union = total_tp + total_fp + total_fn
    global_iou = (total_tp + 1e-7) / (global_union + 1e-7)
    global_dice = (2.0 * total_tp + 1e-7) / (2.0 * total_tp + total_fp + total_fn + 1e-7)
    global_prec = (total_tp + 1e-7) / (total_tp + total_fp + 1e-7)
    global_rec  = (total_tp + 1e-7) / (total_tp + total_fn + 1e-7)
    global_acc  = (total_tp + total_tn) / (total_tp + total_tn + total_fp + total_fn + 1e-7)

    return {
        "global_iou": float(global_iou),
        "mean_pair_iou": float(np.mean(pair_ious)),
        "global_dice": float(global_dice),
        "mean_pair_dice": float(np.mean(pair_dices)),
        "precision": float(global_prec),
        "recall": float(global_rec),
        "pixel_accuracy": float(global_acc),
        "tp": int(total_tp),
        "fp": int(total_fp),
        "fn": int(total_fn),
        "tn": int(total_tn),
    }


def run_orientation_test(model, root: str, img_size: int, batch_size: int, device: torch.device):
    """Controlled orientation test across rotations and flips (RQ2)."""
    orientations = ["rot0", "rot90", "rot180", "rot270", "hflip", "vflip"]
    results = {}

    print("\n" + "=" * 65)
    print("  RUNNING CONTROLLED ORIENTATION ROBUSTNESS BENCHMARK (RQ2)")
    print("=" * 65)

    for ori in orientations:
        ds = ForestChangeDataset(root, split="test", img_size=img_size, orientation_eval=ori)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
        m = evaluate_loader(model, loader, device)
        results[ori] = {
            "iou": m["global_iou"],
            "dice": m["global_dice"],
            "precision": m["precision"],
            "recall": m["recall"],
        }
        print(f"  [{ori:6s}]  IoU: {m['global_iou']*100:6.2f}%  |  Dice: {m['global_dice']*100:6.2f}%")

    ious = [v["iou"] for v in results.values()]
    results["summary"] = {
        "mean_iou": float(np.mean(ious)),
        "std_iou": float(np.std(ious)),
        "max_iou_drop": float(max(ious) - min(ious)),
    }
    print("-" * 65)
    print(f"  Mean Orientation IoU: {results['summary']['mean_iou']*100:.2f}% (Std: {results['summary']['std_iou']*100:.2f}%)")
    print(f"  Max IoU Delta across orientations: {results['summary']['max_iou_drop']*100:.2f}%")
    print("=" * 65 + "\n")
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate Bi-Temporal Deforestation Change Detector")
    parser.add_argument("--config",           required=True, help="Path to config YAML")
    parser.add_argument("--checkpoint",       required=True, help="Path to checkpoint .pt")
    parser.add_argument("--data_dir",         default=None, help="Override dataset root path")
    parser.add_argument("--orientation_test", action="store_true", help="Run controlled orientation robustness benchmark (RQ2)")
    parser.add_argument("--threshold",        type=float, default=0.5, help="Classification probability cutoff")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.data_dir:
        cfg["data"]["root_dir"] = args.data_dir

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation running on: {device}")

    root = cfg["data"]["root_dir"]
    img_size = cfg["data"].get("img_size", 224)
    batch_size = cfg["training"].get("batch_size", 8)

    test_ds = ForestChangeDataset(root, split="test", img_size=img_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    backbone_name = cfg["model"].get("backbone", "resnet50")
    model = build_bitemporal_model(backbone_name, pretrained=False).to(device)

    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["state_dict"] if "state_dict" in ckpt else ckpt)
        epoch_info = ckpt.get("epoch", "unknown")
        print(f"Loaded checkpoint '{args.checkpoint}' (epoch {epoch_info})")
    else:
        print(f"Warning: Checkpoint '{args.checkpoint}' not found. Evaluating uninitialized model.")

    # 1. Standard Test Evaluation
    metrics = evaluate_loader(model, test_loader, device, threshold=args.threshold)

    print("\n" + "=" * 65)
    print("  TEST SPLIT EVALUATION METRICS (FOREST-CHANGE BENCHMARK)")
    print("=" * 65)
    print(f"Deforestation Class IoU:   {metrics['global_iou']*100:.2f}% (Mean Pair: {metrics['mean_pair_iou']*100:.2f}%)")
    print(f"Dice Coefficient (F1):     {metrics['global_dice']*100:.2f}% (Mean Pair: {metrics['mean_pair_dice']*100:.2f}%)")
    print(f"Precision:                 {metrics['precision']*100:.2f}%")
    print(f"Recall:                    {metrics['recall']*100:.2f}%")
    print(f"Pixel Accuracy:            {metrics['pixel_accuracy']*100:.2f}%")
    print(f"Pixel Confusion Matrix:    TP={metrics['tp']:,} | FP={metrics['fp']:,} | FN={metrics['fn']:,} | TN={metrics['tn']:,}")
    print("=" * 65)

    # 2. Orientation Robustness Benchmark (RQ2)
    if args.orientation_test:
        metrics["orientation_robustness"] = run_orientation_test(model, root, img_size, batch_size, device)

    # Save outputs
    res_dir = cfg.get("results", {}).get("dir", "results")
    os.makedirs(res_dir, exist_ok=True)
    json_path = os.path.join(res_dir, f"eval_metrics_siamese_{backbone_name}.json")
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to: {json_path}")


if __name__ == "__main__":
    main()

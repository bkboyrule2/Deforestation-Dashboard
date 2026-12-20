"""
export_weights_only.py
----------------------
Exports lightweight inference-only checkpoints (stripping optimizer states)
for deployment to Hugging Face Spaces and GitHub Releases.

Usage:
    python scripts/export_weights_only.py
"""

import os
from pathlib import Path
import torch

SRC_DIR = Path("checkpoints")
OUT_DIR = Path("deploy_checkpoints")
TARGETS = ["best_siamese_vit_b_16.pt", "best_siamese_resnet50.pt"]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Exporting inference-only weights to: {OUT_DIR.resolve()}\n")

    for name in TARGETS:
        src = SRC_DIR / name
        dst = OUT_DIR / name
        if not src.exists():
            print(f"[SKIP] Missing source checkpoint: {src}")
            continue

        ckpt = torch.load(src, map_location="cpu", weights_only=False)
        slim = {
            "epoch": ckpt.get("epoch"),
            "model_name": ckpt.get("model_name"),
            "val_iou": ckpt.get("val_iou"),
            "val_dice": ckpt.get("val_dice"),
            "state_dict": ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt,
        }
        torch.save(slim, dst)

        src_mb = os.path.getsize(src) / (1024 * 1024)
        dst_mb = os.path.getsize(dst) / (1024 * 1024)
        print(f"[OK] {name}: {src_mb:.1f} MB -> {dst_mb:.1f} MB")


if __name__ == "__main__":
    main()

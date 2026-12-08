"""
inspect_checkpoint.py
---------------------
Loads a saved .pt checkpoint and prints its metadata and architecture summary.
Usage:
    python scripts/inspect_checkpoint.py <path_to_checkpoint.pt>
"""
import sys
import os
import torch

def human_size(num_bytes):
    for unit in ["B", "KB", "MB", "GB"]:
        if num_bytes < 1024:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} GB"

def main():
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/best_siamese_vit_b_16.pt"

    if not os.path.exists(ckpt_path):
        print(f"ERROR: Checkpoint not found at: {ckpt_path}")
        sys.exit(1)

    file_size = os.path.getsize(ckpt_path)
    print(f"\n{'='*65}")
    print(f"  CHECKPOINT INSPECTOR")
    print(f"{'='*65}")
    print(f"  File     : {ckpt_path}")
    print(f"  Size     : {human_size(file_size)}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    print(f"\n--- Stored Metadata ---")
    print(f"  model_name : {ckpt.get('model_name', 'N/A')}")
    print(f"  epoch      : {ckpt.get('epoch', 'N/A')}")
    val_iou  = ckpt.get("val_iou",  None)
    val_dice = ckpt.get("val_dice", None)
    if val_iou is not None:
        print(f"  val_iou    : {val_iou*100:.4f}%")
    if val_dice is not None:
        print(f"  val_dice   : {val_dice*100:.4f}%")
    has_optimizer = "optimizer" in ckpt
    print(f"  optimizer  : {'saved' if has_optimizer else 'not saved'}")

    sd = ckpt.get("state_dict", ckpt)
    keys = list(sd.keys())
    total_params = sum(v.numel() for v in sd.values() if isinstance(v, torch.Tensor))
    total_trainable = sum(v.numel() for v in sd.values() if isinstance(v, torch.Tensor) and v.is_floating_point())

    print(f"\n--- State Dict Summary ---")
    print(f"  Parameter tensors : {len(keys)}")
    print(f"  Total parameters  : {total_params:,}")
    print(f"  Float parameters  : {total_trainable:,}")

    print(f"\n--- First 10 Layers ---")
    for k in keys[:10]:
        v = sd[k]
        if isinstance(v, torch.Tensor):
            print(f"  {k:<60s}  {str(tuple(v.shape)):<20s}  {v.dtype}")

    print(f"\n  ...")

    print(f"\n--- Last 10 Layers (Decoder / Head) ---")
    for k in keys[-10:]:
        v = sd[k]
        if isinstance(v, torch.Tensor):
            print(f"  {k:<60s}  {str(tuple(v.shape)):<20s}  {v.dtype}")

    print(f"\n--- Top-level sections in state_dict ---")
    prefixes = {}
    for k in keys:
        prefix = k.split(".")[0]
        prefixes[prefix] = prefixes.get(prefix, 0) + 1
    for prefix, count in sorted(prefixes.items(), key=lambda x: -x[1]):
        print(f"  {prefix:<40s}  {count} tensors")

    print(f"\n{'='*65}\n")

if __name__ == "__main__":
    main()

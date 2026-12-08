"""
explain_bitemporal.py
---------------------
Explainability module for Bi-Temporal Deforestation Change Detection using Attention Rollout (Abnar & Zuidema, 2020).

Computes:
  1. Attention Rollout for Pre-change Image A (R_A)
  2. Attention Rollout for Post-change Image B (R_B)
  3. Differential Attention Map: Delta_R = |R_B - R_A|
     Highlights where the Vision Transformer's self-attention shifted between observation dates.
  4. Multi-panel visual explanation linking the inputs, predicted mask, and attention differential.
"""

import os
import sys
import argparse
import yaml
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as mcm
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from dataset_bitemporal import ForestChangeDataset
from models_bitemporal import build_bitemporal_model


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def compute_attention_rollout(all_layer_attentions, sample_idx: int = 0, head_fusion: str = "mean", discard_ratio: float = 0.0) -> np.ndarray:
    """
    Computes Attention Rollout matrix across all transformer encoder blocks for a specific sample.
    
    Args:
        all_layer_attentions: list of L tensors, each of shape (B, num_heads, seq_len, seq_len)
        sample_idx: batch index of the sample (default: 0)
    
    Returns:
        heatmap_2d: (14, 14) numpy array
    """
    seq_len = all_layer_attentions[0].shape[-1]
    eye = torch.eye(seq_len, device=all_layer_attentions[0].device)
    rollout = eye.clone()

    for attn in all_layer_attentions:
        attn_sample = attn[sample_idx]  # (num_heads, seq_len, seq_len)
        if head_fusion == "mean":
            attn_fused = attn_sample.mean(dim=0)
        elif head_fusion == "max":
            attn_fused = attn_sample.max(dim=0)[0]
        else:
            raise ValueError(f"Unknown head_fusion: {head_fusion}")

        if discard_ratio > 0.0:
            flat = attn_fused.flatten()
            val, _ = torch.topk(flat, int(len(flat) * discard_ratio), largest=False)
            attn_fused[attn_fused <= val[-1]] = 0.0

        attn_with_identity = 0.5 * attn_fused + 0.5 * eye
        attn_norm = attn_with_identity / attn_with_identity.sum(dim=-1, keepdim=True)
        rollout = torch.matmul(attn_norm, rollout)

    cls_to_patches = rollout[0, 1:].detach().cpu().numpy()
    grid_size = int(np.sqrt(cls_to_patches.shape[0]))
    return cls_to_patches.reshape(grid_size, grid_size)


def compute_bitemporal_attention_difference(attn_list_a, attn_list_b, sample_idx: int = 0, target_size=(224, 224)):
    """
    Computes Attention Rollout for A and B, takes absolute difference, and upsamples.
    """
    rollout_a = compute_attention_rollout(attn_list_a, sample_idx=sample_idx)
    rollout_b = compute_attention_rollout(attn_list_b, sample_idx=sample_idx)

    # Differential attention
    delta = np.abs(rollout_b - rollout_a)

    # Upsample
    t_delta = torch.from_numpy(delta).unsqueeze(0).unsqueeze(0).float()
    t_up = F.interpolate(t_delta, size=target_size, mode="bilinear", align_corners=False)
    heatmap = t_up.squeeze().numpy()

    # Min-max normalization
    h_min, h_max = heatmap.min(), heatmap.max()
    if h_max > h_min:
        heatmap = (heatmap - h_min) / (h_max - h_min)
    else:
        heatmap = np.zeros_like(heatmap)

    return heatmap, rollout_a, rollout_b


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Converts (3, H, W) normalized tensor back to (H, W, 3) uint8 image."""
    mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
    img_np = tensor.detach().cpu().numpy()
    img_np = (img_np * std + mean) * 255.0
    img_np = np.clip(img_np, 0, 255).astype(np.uint8)
    return np.transpose(img_np, (1, 2, 0))


def create_mask_overlay(image_np: np.ndarray, mask_bin: np.ndarray, color=(255, 50, 50), alpha: float = 0.5) -> np.ndarray:
    """Overlays a binary deforestation mask onto an RGB image with red tint."""
    overlay = image_np.copy().astype(np.float32)
    mask_indices = mask_bin > 0.5

    for c in range(3):
        overlay[mask_indices, c] = (1.0 - alpha) * overlay[mask_indices, c] + alpha * color[c]

    return np.clip(overlay, 0, 255).astype(np.uint8)


def create_heatmap_overlay(image_np: np.ndarray, heatmap: np.ndarray, alpha: float = 0.5, colormap_name: str = "turbo") -> np.ndarray:
    """Blends an RGB image with a normalized heatmap."""
    try:
        cmap = plt.get_cmap(colormap_name)
    except AttributeError:
        cmap = mcm.get_cmap(colormap_name)

    colored = cmap(heatmap)[..., :3]
    norm_img = image_np.astype(np.float32) / 255.0
    blended = (1.0 - alpha) * norm_img + alpha * colored
    return np.clip(blended * 255.0, 0, 255).astype(np.uint8)


def plot_bitemporal_explanation(
    img_a_np: np.ndarray,
    img_b_np: np.ndarray,
    gt_mask_np: np.ndarray,
    pred_mask_np: np.ndarray,
    diff_heatmap: np.ndarray,
    title: str = "Bi-Temporal Deforestation Change Analysis",
    save_path: str = None,
):
    """
    Renders a 5-panel explanatory display:
      1. Image A (Before)
      2. Image B (After)
      3. Ground Truth Mask
      4. Predicted Mask & Overlay on Image B
      5. Attention Rollout Differential Heatmap (ViT)
    """
    pred_overlay = create_mask_overlay(img_b_np, pred_mask_np)
    attn_overlay = create_heatmap_overlay(img_b_np, diff_heatmap)

    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2))

    axes[0].imshow(img_a_np)
    axes[0].set_title("1. Image A (Before)", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(img_b_np)
    axes[1].set_title("2. Image B (After)", fontsize=11, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(gt_mask_np, cmap="gray")
    gt_pct = (gt_mask_np > 0.5).sum() / gt_mask_np.size * 100
    axes[2].set_title(f"3. Ground Truth ({gt_pct:.1f}%)", fontsize=11, fontweight="bold")
    axes[2].axis("off")

    axes[3].imshow(pred_overlay)
    pred_pct = (pred_mask_np > 0.5).sum() / pred_mask_np.size * 100
    axes[3].set_title(f"4. Predicted Overlay ({pred_pct:.1f}%)", fontsize=11, fontweight="bold")
    axes[3].axis("off")

    im = axes[4].imshow(diff_heatmap, cmap="turbo")
    axes[4].set_title("5. Attention Shift (|Delta R|)", fontsize=11, fontweight="bold")
    axes[4].axis("off")
    plt.colorbar(im, ax=axes[4], fraction=0.046, pad=0.04)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved explanation figure to: {save_path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Bi-Temporal Attention Rollout Explainability")
    parser.add_argument("--config",     required=True, help="Path to config YAML")
    parser.add_argument("--checkpoint", default=None, help="Path to checkpoint .pt")
    parser.add_argument("--data_dir",   default=None, help="Override dataset root path")
    parser.add_argument("--index",      type=int, default=0, help="Test sample index to inspect")
    parser.add_argument("--save_dir",   default="results", help="Directory to save figures")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Explainability running on: {device}")

    root = args.data_dir or cfg["data"]["root_dir"]
    ds = ForestChangeDataset(root, split="test", img_size=cfg["data"].get("img_size", 224))
    sample = ds[args.index]

    img_a = sample["image_A"].unsqueeze(0).to(device)
    img_b = sample["image_B"].unsqueeze(0).to(device)
    gt_mask = sample["mask"].squeeze().numpy()

    # Load Siamese ViT
    model = build_bitemporal_model("vit_b_16", pretrained=True).to(device)
    if args.checkpoint and os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["state_dict"] if "state_dict" in ckpt else ckpt)
        print(f"Loaded weights from {args.checkpoint}")
    else:
        print("Using pretrained ViT weights for demonstration.")

    model.eval()
    with torch.no_grad():
        logits, attn_a, attn_b = model.forward_with_attention(img_a, img_b)
        probs = torch.sigmoid(logits).squeeze().cpu().numpy()
        pred_mask = (probs >= 0.5).astype(np.float32)

        diff_heatmap, _, _ = compute_bitemporal_attention_difference(attn_a, attn_b)

    img_a_np = denormalize_image(sample["image_A"])
    img_b_np = denormalize_image(sample["image_B"])

    save_path = os.path.join(args.save_dir, f"bitemporal_rollout_sample_{args.index}_{sample['filename']}.png")
    plot_bitemporal_explanation(
        img_a_np, img_b_np, gt_mask, pred_mask, diff_heatmap,
        title=f"Bi-Temporal Change Analysis: {sample['filename']}",
        save_path=save_path
    )


if __name__ == "__main__":
    main()

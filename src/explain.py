"""
explain.py
----------
Explainability / saliency maps for the ForestNet classifier using Captum.

Techniques available:
  - GradCAM (via torchvision hook utility)
  - Integrated Gradients (via Captum)
  - SHAP (via Captum KernelShap)

Usage:
    python explain.py --config ../configs/local_smoke.yaml \
                      --checkpoint ../checkpoints/best_resnet50.pt \
                      --method gradcam \
                      --index 0
"""

import os
import sys
import argparse
import yaml
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from dataset import ForestNetDataset, IDX_TO_MERGED_LABEL
from models import build_model


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ------------------------------------------------------------------
# GradCAM (simple hook-based, no extra library needed)
# ------------------------------------------------------------------
class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model  = model
        self.grads  = None
        self.acts   = None
        self._hooks = []
        self._hooks.append(
            target_layer.register_forward_hook(self._save_acts)
        )
        self._hooks.append(
            target_layer.register_full_backward_hook(self._save_grads)
        )

    def _save_acts(self, _, __, output):
        self.acts = output.detach()

    def _save_grads(self, _, __, grad_output):
        self.grads = grad_output[0].detach()

    def __call__(self, image: torch.Tensor, class_idx: int = None):
        self.model.eval()
        logits = self.model(image)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        self.model.zero_grad()
        logits[0, class_idx].backward()

        weights  = self.grads.mean(dim=(2, 3), keepdim=True)
        cam      = (weights * self.acts).sum(dim=1, keepdim=True)
        cam      = torch.relu(cam)
        cam      = cam - cam.min()
        cam      = cam / (cam.max() + 1e-8)
        return cam.squeeze().cpu().numpy(), class_idx

    def remove(self):
        for h in self._hooks:
            h.remove()


# ------------------------------------------------------------------
# Integrated Gradients (requires captum)
# ------------------------------------------------------------------
def integrated_gradients(model, image: torch.Tensor, label: int, device):
    try:
        from captum.attr import IntegratedGradients
    except ImportError:
        raise ImportError("Install captum: pip install captum")

    model.eval()
    ig   = IntegratedGradients(model)
    attr = ig.attribute(image.to(device), target=label, n_steps=50)
    attr = attr.squeeze().cpu().numpy()
    # average over channels for visualization
    return np.mean(np.abs(attr), axis=0)


# ------------------------------------------------------------------
# Visualize
# ------------------------------------------------------------------
def visualize(image_np: np.ndarray, cam: np.ndarray, title: str, save_path: str = None):
    import cv2  # optional – fall back to plt if unavailable
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(image_np)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(cam, cmap="jet")
    axes[1].set_title("Saliency map")
    axes[1].axis("off")

    # Overlay
    import matplotlib.cm as mcm
    colormap = mcm.get_cmap("jet")
    cam_rgb  = colormap(cam)[..., :3]
    overlay  = 0.5 * image_np / 255.0 + 0.5 * cam_rgb
    overlay  = np.clip(overlay, 0, 1)
    axes[2].imshow(overlay)
    axes[2].set_title("Overlay")
    axes[2].axis("off")

    fig.suptitle(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.show()


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main(cfg, checkpoint_path, method, sample_index):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root   = cfg["data"]["root_dir"]
    ds     = ForestNetDataset(root, split="test", img_size=cfg["data"].get("img_size", 224))
    sample = ds[sample_index]

    image  = sample["image"].unsqueeze(0).to(device)   # (1, 3, H, W)
    label  = sample["label"].item()

    model  = build_model(cfg["model"]).to(device)
    ckpt   = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])

    true_label_name = IDX_TO_MERGED_LABEL[label]

    if method == "gradcam":
        # Target the last convolutional layer of the backbone
        backbone = cfg["model"]["backbone"]
        if backbone == "resnet50":
            target_layer = model.backbone.layer4[-1]
        elif backbone == "efficientnet_b2":
            target_layer = model.backbone.features[-1]
        else:
            raise ValueError("GradCAM not implemented for ViT — use 'ig' instead.")

        gcam = GradCAM(model, target_layer)
        cam, pred_idx = gcam(image)
        gcam.remove()
        pred_name = IDX_TO_MERGED_LABEL[pred_idx]

        # Denormalize image for display
        mean = np.array([0.485, 0.456, 0.406])
        std  = np.array([0.229, 0.224, 0.225])
        img_np = image.squeeze().cpu().permute(1, 2, 0).numpy()
        img_np = (img_np * std + mean) * 255
        img_np = np.clip(img_np, 0, 255).astype(np.uint8)

        import cv2
        cam_resized = cv2.resize(cam, (img_np.shape[1], img_np.shape[0]))
        os.makedirs("../results", exist_ok=True)
        visualize(img_np, cam_resized,
                  title=f"True: {true_label_name} | Pred: {pred_name}",
                  save_path=f"../results/gradcam_sample{sample_index}.png")

    elif method == "ig":
        attr = integrated_gradients(model, image, label, device)
        mean = np.array([0.485, 0.456, 0.406])
        std  = np.array([0.229, 0.224, 0.225])
        img_np = image.squeeze().cpu().permute(1, 2, 0).numpy()
        img_np = (img_np * std + mean) * 255
        img_np = np.clip(img_np, 0, 255).astype(np.uint8)
        os.makedirs("../results", exist_ok=True)
        visualize(img_np, attr,
                  title=f"Integrated Gradients — True: {true_label_name}",
                  save_path=f"../results/ig_sample{sample_index}.png")
    else:
        raise ValueError(f"Unknown method: {method!r}. Choose 'gradcam' or 'ig'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",     required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--method",     default="gradcam", choices=["gradcam", "ig"])
    parser.add_argument("--index",      type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    main(cfg, args.checkpoint, args.method, args.index)

"""
loss.py
-------
Compound loss functions and segmentation metrics for bi-temporal deforestation change detection.

Implements:
  - BCEWithDiceLoss: Combined Binary Cross-Entropy with positive class weighting and Soft Dice Loss.
  - IoU (Intersection over Union) for the deforestation change class.
  - Dice Coefficient / F1-Score.
  - Precision, Recall, and Pixel Confusion statistics.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    """
    Differentiable Soft Dice Loss for binary segmentation under extreme class imbalance.
    """

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)

        intersection = (probs_flat * targets_flat).sum()
        cardinality = probs_flat.sum() + targets_flat.sum()

        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice_score


class BCEWithDiceLoss(nn.Module):
    """
    Compound loss function: BCE + lambda * Dice.
    
    Args:
        pos_weight: Weight for the minority (deforestation) class in BCE.
        dice_weight: Weight lambda multiplying the Dice loss component.
        smooth: Smoothing epsilon for Dice computation.
    """

    def __init__(self, pos_weight: float = 10.0, dice_weight: float = 1.0, smooth: float = 1.0):
        super().__init__()
        self.dice_weight = dice_weight
        pos_weight_tensor = torch.tensor([pos_weight]) if pos_weight > 1.0 else None
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
        self.dice = SoftDiceLoss(smooth=smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Move pos_weight to same device if configured
        if self.bce.pos_weight is not None and self.bce.pos_weight.device != logits.device:
            self.bce.pos_weight = self.bce.pos_weight.to(logits.device)

        loss_bce = self.bce(logits, targets)
        loss_dice = self.dice(logits, targets)
        return loss_bce + self.dice_weight * loss_dice


# ------------------------------------------------------------------
# Pixel-Level Metrics
# ------------------------------------------------------------------
def compute_segmentation_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-7,
) -> dict:
    """
    Computes IoU, Dice, Precision, Recall, and Accuracy on binary segmentation predictions.

    Args:
        logits: (B, 1, H, W) raw model output
        targets: (B, 1, H, W) ground truth in {0.0, 1.0}
        threshold: probability cutoff for positive classification

    Returns:
        dict containing iou, dice, precision, recall, pixel_acc
    """
    with torch.no_grad():
        probs = torch.sigmoid(logits)
        preds = (probs >= threshold).float()

        p_flat = preds.view(-1)
        t_flat = targets.view(-1)

        tp = (p_flat * t_flat).sum().item()
        fp = (p_flat * (1.0 - t_flat)).sum().item()
        fn = ((1.0 - p_flat) * t_flat).sum().item()
        tn = ((1.0 - p_flat) * (1.0 - t_flat)).sum().item()

        # Deforestation-class IoU (Intersection over Union)
        union = tp + fp + fn
        iou = (tp + eps) / (union + eps) if union > 0 else 1.0

        # Dice / F1
        dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)

        # Precision & Recall
        precision = (tp + eps) / (tp + fp + eps)
        recall = (tp + eps) / (tp + fn + eps)

        # Pixel Accuracy
        pixel_acc = (tp + tn) / (tp + tn + fp + fn)

        return {
            "iou": float(iou),
            "dice": float(dice),
            "precision": float(precision),
            "recall": float(recall),
            "pixel_acc": float(pixel_acc),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
        }


if __name__ == "__main__":
    print("=== Testing BCEWithDiceLoss & Metrics ===")
    criterion = BCEWithDiceLoss(pos_weight=10.0, dice_weight=1.0)
    dummy_logits = torch.randn(2, 1, 224, 224)
    dummy_targets = (torch.rand(2, 1, 224, 224) > 0.95).float()  # 5% deforestation

    loss = criterion(dummy_logits, dummy_targets)
    metrics = compute_segmentation_metrics(dummy_logits, dummy_targets)

    print(f"Loss: {loss.item():.4f}")
    print(f"Metrics: IoU={metrics['iou']*100:.2f}% | Dice={metrics['dice']*100:.2f}% | Precision={metrics['precision']*100:.2f}% | Recall={metrics['recall']*100:.2f}%")
    print("OK — loss and metrics computed successfully!")

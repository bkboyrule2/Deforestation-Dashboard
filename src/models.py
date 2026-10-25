"""
models.py
---------
Model definitions for the ForestNet classification task.

Provided architectures:
  - ResNet-50 (baseline CNN)
  - EfficientNet-B2 (efficient CNN)
  - ViT-B/16 (Vision Transformer)

All models output logits of shape (B, num_classes).
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import (
    ResNet50_Weights,
    EfficientNet_B2_Weights,
    ViT_B_16_Weights,
)

from dataset import NUM_CLASSES


# ------------------------------------------------------------------
# Generic wrapper
# ------------------------------------------------------------------
class ForestNetClassifier(nn.Module):
    """
    Thin wrapper that swaps the final classification head of a
    pretrained backbone and (optionally) fuses auxiliary features.

    Args:
        backbone_name : 'resnet50' | 'efficientnet_b2' | 'vit_b_16'
        num_classes   : number of output classes
        pretrained    : load ImageNet weights
        aux_dim       : if > 0, append a small MLP branch for auxiliary data
        freeze_backbone: freeze feature extractor weights (useful for quick tests)
    """

    def __init__(
        self,
        backbone_name: str = "resnet50",
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        aux_dim: int = 0,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.aux_dim = aux_dim

        # ---- Build backbone ----
        if backbone_name == "resnet50":
            weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
            base = models.resnet50(weights=weights)
            feat_dim = base.fc.in_features
            base.fc = nn.Identity()
            self.backbone = base

        elif backbone_name == "efficientnet_b2":
            weights = EfficientNet_B2_Weights.IMAGENET1K_V1 if pretrained else None
            base = models.efficientnet_b2(weights=weights)
            feat_dim = base.classifier[1].in_features
            base.classifier = nn.Identity()
            self.backbone = base

        elif backbone_name == "vit_b_16":
            weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
            base = models.vit_b_16(weights=weights)
            feat_dim = base.heads.head.in_features
            base.heads = nn.Identity()
            self.backbone = base

        else:
            raise ValueError(f"Unknown backbone: {backbone_name!r}. "
                             "Choose 'resnet50', 'efficientnet_b2', or 'vit_b_16'.")

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        # ---- Optional auxiliary MLP ----
        head_in = feat_dim
        if aux_dim > 0:
            self.aux_mlp = nn.Sequential(
                nn.Linear(aux_dim, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 64),
                nn.ReLU(),
            )
            head_in += 64
        else:
            self.aux_mlp = None

        # ---- Classification head ----
        self.head = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(head_in, num_classes),
        )

    def forward(self, image: torch.Tensor, auxiliary: torch.Tensor = None):
        feats = self.backbone(image)   # (B, feat_dim)

        if self.aux_mlp is not None and auxiliary is not None:
            aux_feats = self.aux_mlp(auxiliary)
            feats = torch.cat([feats, aux_feats], dim=1)

        return self.head(feats)        # (B, num_classes)


# ------------------------------------------------------------------
# Convenience factory
# ------------------------------------------------------------------
def build_model(cfg: dict) -> ForestNetClassifier:
    """
    Build a model from a config dict.  Expected keys:
        backbone      (str)   : model architecture
        num_classes   (int)   : output size
        pretrained    (bool)  : use ImageNet weights
        aux_dim       (int)   : auxiliary feature dimension (0 = disabled)
        freeze_backbone (bool): freeze backbone weights
    """
    return ForestNetClassifier(
        backbone_name   = cfg.get("backbone",       "resnet50"),
        num_classes     = cfg.get("num_classes",    NUM_CLASSES),
        pretrained      = cfg.get("pretrained",     True),
        aux_dim         = cfg.get("aux_dim",        0),
        freeze_backbone = cfg.get("freeze_backbone",False),
    )


# ------------------------------------------------------------------
# Quick smoke-test
# ------------------------------------------------------------------
if __name__ == "__main__":
    for name in ("resnet50", "efficientnet_b2", "vit_b_16"):
        m = ForestNetClassifier(backbone_name=name, pretrained=False)
        x = torch.randn(2, 3, 224, 224)
        out = m(x)
        print(f"[{name}] output shape: {tuple(out.shape)}")
    print("OK — all backbones forward-pass correctly.")

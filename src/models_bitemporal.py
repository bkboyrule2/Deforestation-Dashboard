"""
models_bitemporal.py
--------------------
Siamese Neural Network Architectures for Bi-Temporal Deforestation Change Detection.

Architectures:
  1. SiameseResNet50ChangeDetector:
     - Shared ResNet-50 encoder extracting multi-scale feature pyramids.
     - Multi-scale bi-temporal fusion: [F_A, F_B, |F_B - F_A|].
     - U-Net style feature aggregation decoder -> binary segmentation mask.
  
  2. SiameseViTChangeSegmenter:
     - Shared ViT-Base/16 encoder extracting patch tokens.
     - Patch-level temporal difference & feature fusion.
     - Progressive convolutional upsampling decoder -> binary segmentation mask.
     - Supports forward_with_attention() for Bi-Temporal Attention Rollout.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import ResNet50_Weights, ViT_B_16_Weights


# ------------------------------------------------------------------
# Decoder Blocks
# ------------------------------------------------------------------
class ConvBlock(nn.Module):
    """Two-layer convolutional block with BatchNorm and ReLU."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


# ------------------------------------------------------------------
# 1. Siamese ResNet-50 Change Detector (Baseline CNN)
# ------------------------------------------------------------------
class SiameseResNet50ChangeDetector(nn.Module):
    """
    Siamese ResNet-50 with multi-scale difference fusion and U-Net decoder.
    """

    def __init__(self, pretrained: bool = True, freeze_encoder: bool = False):
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        base = models.resnet50(weights=weights)

        # Encoder stages
        self.init_conv = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1  # 256 ch, stride 4
        self.layer2 = base.layer2  # 512 ch, stride 8
        self.layer3 = base.layer3  # 1024 ch, stride 16
        self.layer4 = base.layer4  # 2048 ch, stride 32

        if freeze_encoder:
            for p in self.parameters():
                p.requires_grad = False

        # Multi-scale fusion projections: [F_A, F_B, |F_B - F_A|] -> fused_ch
        self.fuse4 = nn.Sequential(nn.Conv2d(2048 * 3, 512, kernel_size=1, bias=False), nn.BatchNorm2d(512), nn.ReLU(True))
        self.fuse3 = nn.Sequential(nn.Conv2d(1024 * 3, 256, kernel_size=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(True))
        self.fuse2 = nn.Sequential(nn.Conv2d(512 * 3, 128, kernel_size=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(True))
        self.fuse1 = nn.Sequential(nn.Conv2d(256 * 3, 64, kernel_size=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True))

        # U-Net style progressive decoder
        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(256 + 256, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(128 + 128, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(64 + 64, 64)

        # Final upsampling from stride 4 to original resolution
        self.final_up = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            nn.Conv2d(16, 1, kernel_size=1),
        )

    def _extract_pyramid(self, x):
        c1 = self.init_conv(x)
        l1 = self.layer1(c1)  # stride 4
        l2 = self.layer2(l1)  # stride 8
        l3 = self.layer3(l2)  # stride 16
        l4 = self.layer4(l3)  # stride 32
        return l1, l2, l3, l4

    def _fuse_level(self, fa, fb, fuse_layer):
        diff = torch.abs(fb - fa)
        cat = torch.cat([fa, fb, diff], dim=1)
        return fuse_layer(cat)

    def forward(self, img_a: torch.Tensor, img_b: torch.Tensor) -> torch.Tensor:
        # Extract features through shared encoder
        a1, a2, a3, a4 = self._extract_pyramid(img_a)
        b1, b2, b3, b4 = self._extract_pyramid(img_b)

        # Fuse bi-temporal features
        f4 = self._fuse_level(a4, b4, self.fuse4)
        f3 = self._fuse_level(a3, b3, self.fuse3)
        f2 = self._fuse_level(a2, b2, self.fuse2)
        f1 = self._fuse_level(a1, b1, self.fuse1)

        # Decode
        x = self.up4(f4)
        x = self.dec3(torch.cat([x, f3], dim=1))

        x = self.up3(x)
        x = self.dec2(torch.cat([x, f2], dim=1))

        x = self.up2(x)
        x = self.dec1(torch.cat([x, f1], dim=1))

        logits = self.final_up(x)
        return logits


# ------------------------------------------------------------------
# 2. Siamese Vision Transformer (ViT-Base/16) Change Segmenter
# ------------------------------------------------------------------
class SiameseViTChangeSegmenter(nn.Module):
    """
    Siamese Vision Transformer with patch temporal fusion and progressive decoder.
    Supports forward_with_attention() to generate Bi-Temporal Attention Rollout heatmaps.
    """

    def __init__(self, pretrained: bool = True, freeze_encoder: bool = False, img_size: int = 224):
        super().__init__()
        self.img_size = img_size
        weights = ViT_B_16_Weights.DEFAULT if pretrained else None
        base = models.vit_b_16(weights=weights)

        self.vit = base
        self.vit.heads = nn.Identity()  # remove classification head

        if freeze_encoder:
            for p in self.vit.parameters():
                p.requires_grad = False

        embed_dim = 768
        fused_dim = 384

        # Token temporal fusion: [T_A, T_B, |T_B - T_A|] -> fused_dim
        self.token_fuse = nn.Sequential(
            nn.Linear(embed_dim * 3, fused_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )

        # Progressive spatial decoder: (B, fused_dim, 14, 14) -> (B, 1, 224, 224)
        self.decoder = nn.Sequential(
            # 14x14 -> 28x28
            nn.ConvTranspose2d(fused_dim, 256, kernel_size=2, stride=2),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            ConvBlock(256, 256),

            # 28x28 -> 56x56
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            ConvBlock(128, 128),

            # 56x56 -> 112x112
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            ConvBlock(64, 64),

            # 112x112 -> 224x224
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def _forward_vit(self, x: torch.Tensor, return_attention: bool = False):
        n = x.shape[0]
        tokens = self.vit._process_input(x)
        cls_token = self.vit.class_token.expand(n, -1, -1)
        tokens = torch.cat([cls_token, tokens], dim=1)
        tokens = tokens + self.vit.encoder.pos_embedding
        tokens = self.vit.encoder.dropout(tokens)

        attentions = []
        for blk in self.vit.encoder.layers:
            x_ln = blk.ln_1(tokens)
            attn_out, attn_w = blk.self_attention(
                x_ln, x_ln, x_ln,
                need_weights=return_attention,
                average_attn_weights=False
            )
            tokens = tokens + blk.dropout(attn_out)
            tokens = tokens + blk.mlp(blk.ln_2(tokens))
            if return_attention:
                attentions.append(attn_w.detach())

        tokens = self.vit.encoder.ln(tokens)
        patch_tokens = tokens[:, 1:]  # (B, 196, 768), exclude CLS token

        if return_attention:
            return patch_tokens, attentions
        return patch_tokens

    def forward(self, img_a: torch.Tensor, img_b: torch.Tensor) -> torch.Tensor:
        tok_a = self._forward_vit(img_a, return_attention=False)
        tok_b = self._forward_vit(img_b, return_attention=False)

        # Temporal difference & fusion
        diff = torch.abs(tok_b - tok_a)
        fused = torch.cat([tok_a, tok_b, diff], dim=-1)  # (B, 196, 768*3)
        fused = self.token_fuse(fused)                   # (B, 196, fused_dim)

        # Reshape to spatial feature grid: (B, fused_dim, 14, 14)
        b, num_patches, c = fused.shape
        grid_size = int(num_patches ** 0.5)
        grid = fused.transpose(1, 2).reshape(b, c, grid_size, grid_size)

        logits = self.decoder(grid)
        return logits

    def forward_with_attention(self, img_a: torch.Tensor, img_b: torch.Tensor):
        """
        Runs bi-temporal forward pass while extracting self-attention weights from both images
        for Attention Rollout analysis.
        """
        tok_a, attn_a = self._forward_vit(img_a, return_attention=True)
        tok_b, attn_b = self._forward_vit(img_b, return_attention=True)

        diff = torch.abs(tok_b - tok_a)
        fused = torch.cat([tok_a, tok_b, diff], dim=-1)
        fused = self.token_fuse(fused)

        b, num_patches, c = fused.shape
        grid_size = int(num_patches ** 0.5)
        grid = fused.transpose(1, 2).reshape(b, c, grid_size, grid_size)

        logits = self.decoder(grid)
        return logits, attn_a, attn_b


def build_bitemporal_model(model_name: str, pretrained: bool = True, freeze_encoder: bool = False):
    """Model factory for bi-temporal deforestation architectures."""
    if model_name.lower() in ("resnet50", "siamese_resnet50"):
        return SiameseResNet50ChangeDetector(pretrained=pretrained, freeze_encoder=freeze_encoder)
    elif model_name.lower() in ("vit_b_16", "vit", "siamese_vit", "vit_base_patch16_224", "vit-b-16", "vit_base"):
        return SiameseViTChangeSegmenter(pretrained=pretrained, freeze_encoder=freeze_encoder)
    else:
        raise ValueError(f"Unknown model_name: {model_name}. Choose 'resnet50' or 'vit_b_16'.")


if __name__ == "__main__":
    print("=== Testing Siamese Change Detection Models ===")
    x_a = torch.randn(2, 3, 224, 224)
    x_b = torch.randn(2, 3, 224, 224)

    # 1. ResNet-50
    m_resnet = SiameseResNet50ChangeDetector(pretrained=False)
    m_resnet.eval()
    with torch.no_grad():
        out_res = m_resnet(x_a, x_b)
    print(f"[Siamese ResNet-50] Output shape: {tuple(out_res.shape)} (Expected: (2, 1, 224, 224))")

    # 2. ViT-B/16
    m_vit = SiameseViTChangeSegmenter(pretrained=False)
    m_vit.eval()
    with torch.no_grad():
        out_vit, attn_a, attn_b = m_vit.forward_with_attention(x_a, x_b)
    print(f"[Siamese ViT-B/16]  Output shape: {tuple(out_vit.shape)} (Expected: (2, 1, 224, 224))")
    print(f"Attention layers captured: {len(attn_a)} | Layer 0 shape: {tuple(attn_a[0].shape)}")
    print("OK — all Siamese models instantiated and forward passes succeeded!")

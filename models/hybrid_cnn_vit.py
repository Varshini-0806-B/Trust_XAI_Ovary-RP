"""Uncertainty-Ready Hybrid CNN-Vision Transformer with Cross-Attention Gated Fusion."""

from __future__ import annotations

from typing import Any

import timm
import torch
import torch.nn as nn


class CrossAttentionGatedFusion(nn.Module):
    """Bidirectional Multi-Head Cross-Attention + Sigmoid Gated Feature Fusion.

    Fuses local CNN spatial tokens (7x7 = 49 tokens) with global ViT tokens
    ([CLS] + 14x14 = 196 patch tokens) in a shared embedding space.
    """

    def __init__(self, embed_dim: int = 256, num_heads: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)

        self.cnn_to_vit_attn = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            dropout=float(dropout) * 0.5,
            batch_first=True,
        )
        self.vit_to_cnn_attn = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            dropout=float(dropout) * 0.5,
            batch_first=True,
        )

        self.norm_cnn = nn.LayerNorm(self.embed_dim)
        self.norm_vit = nn.LayerNorm(self.embed_dim)

        # Learned gate balancing local CNN representation vs global ViT representation
        self.gate_mlp = nn.Sequential(
            nn.Linear(self.embed_dim * 2, self.embed_dim),
            nn.GELU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.Sigmoid(),
        )
        self.interaction_proj = nn.Sequential(
            nn.Linear(self.embed_dim * 2, self.embed_dim),
            nn.GELU(),
            nn.Dropout(p=float(dropout)),
        )
        self.out_norm = nn.LayerNorm(self.embed_dim)

    def forward(
        self,
        cnn_tokens: torch.Tensor,
        vit_cls: torch.Tensor,
        vit_patches: torch.Tensor,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # 1. CNN spatial tokens attend to ViT patch tokens (local queries global)
        cnn_cross, cnn_attn_w = self.cnn_to_vit_attn(
            query=cnn_tokens,
            key=vit_patches,
            value=vit_patches,
            need_weights=return_attention,
            average_attn_weights=True,
        )
        cnn_enriched = self.norm_cnn(cnn_tokens + cnn_cross)
        cnn_pooled = cnn_enriched.mean(dim=1)  # (B, D)

        # 2. ViT CLS token attends to CNN spatial tokens (global queries local)
        vit_cross, vit_attn_w = self.vit_to_cnn_attn(
            query=vit_cls,
            key=cnn_tokens,
            value=cnn_tokens,
            need_weights=return_attention,
            average_attn_weights=True,
        )
        vit_enriched = self.norm_vit(vit_cls + vit_cross).squeeze(1)  # (B, D)

        # 3. Gated adaptive fusion + bilinear-style concatenated interaction
        combined = torch.cat([cnn_pooled, vit_enriched], dim=-1)  # (B, 2D)
        gate = self.gate_mlp(combined)  # (B, D) in [0, 1]
        gated_mix = gate * cnn_pooled + (1.0 - gate) * vit_enriched
        fused = self.out_norm(gated_mix + self.interaction_proj(combined))

        aux: dict[str, torch.Tensor] = {"gate_weights": gate}
        if return_attention:
            if cnn_attn_w is not None:
                aux["cnn_to_vit_attn"] = cnn_attn_w
            if vit_attn_w is not None:
                aux["vit_to_cnn_attn"] = vit_attn_w
        return fused, aux


class HybridCNNViT(nn.Module):
    """Hybrid EfficientNet-B0 + ViT-S/16 architecture with cross-attention gated fusion."""

    def __init__(
        self,
        cnn_backbone: str = "efficientnet_b0",
        vit_backbone: str = "vit_small_patch16_224",
        num_classes: int = 8,
        pretrained: bool = True,
        embed_dim: int = 256,
        num_attention_heads: int = 4,
        dropout: float = 0.30,
        drop_path: float = 0.10,
    ) -> None:
        super().__init__()
        self.cnn_backbone_name = cnn_backbone
        self.vit_backbone_name = vit_backbone
        self.num_classes = int(num_classes)
        self.embed_dim = int(embed_dim)

        # 1. Pretrained CNN and ViT feature extractors
        self.cnn_backbone = timm.create_model(
            cnn_backbone,
            pretrained=pretrained,
            num_classes=0,
            drop_rate=0.0,
            drop_path_rate=float(drop_path),
        )
        self.vit_backbone = timm.create_model(
            vit_backbone,
            pretrained=pretrained,
            num_classes=0,
            drop_rate=0.0,
            drop_path_rate=float(drop_path),
        )
        self.cnn_pretrained_cfg: dict[str, Any] = dict(getattr(self.cnn_backbone, "pretrained_cfg", {}))
        self.vit_pretrained_cfg: dict[str, Any] = dict(getattr(self.vit_backbone, "pretrained_cfg", {}))

        cnn_dim = int(self.cnn_backbone.num_features)
        vit_dim = int(self.vit_backbone.num_features)

        # 2. Feature dimension projections to shared embedding dimension D
        self.cnn_proj = nn.Sequential(
            nn.Linear(cnn_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
            nn.GELU(),
        )
        self.vit_proj = nn.Sequential(
            nn.Linear(vit_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
            nn.GELU(),
        )

        # Learnable spatial positional embedding for CNN grid (49 tokens for 224x224 -> 7x7)
        num_cnn_tokens = 49
        self.cnn_pos_embed = nn.Parameter(torch.zeros(1, num_cnn_tokens, self.embed_dim))
        nn.init.trunc_normal_(self.cnn_pos_embed, std=0.02)

        # 3. Attention-based feature fusion
        self.fusion = CrossAttentionGatedFusion(
            embed_dim=self.embed_dim,
            num_heads=int(num_attention_heads),
            dropout=float(dropout),
        )

        # 4. Dropout + Classification Head (MC Dropout compatible)
        self.classifier = nn.Sequential(
            nn.Dropout(p=float(dropout)),
            nn.Linear(self.embed_dim, self.embed_dim // 2),
            nn.GELU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(self.embed_dim // 2, self.num_classes),
        )

    def extract_cnn_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Extract CNN spatial feature map (B, C, H', W') and flatten to tokens (B, H'*W', D)."""
        feat_map = self.cnn_backbone.forward_features(x)
        if feat_map.ndim == 4:
            b, c, h, w = feat_map.shape
            tokens = feat_map.flatten(2).transpose(1, 2)  # (B, H*W, C)
        elif feat_map.ndim == 3:
            tokens = feat_map
        else:
            raise ValueError(f"Unexpected CNN feature shape: {feat_map.shape}")

        projected = self.cnn_proj(tokens)
        if projected.shape[1] == self.cnn_pos_embed.shape[1]:
            projected = projected + self.cnn_pos_embed
        return projected

    def extract_vit_tokens(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract ViT [CLS] and patch tokens projected into shared dimension D."""
        vit_feats = self.vit_backbone.forward_features(x)
        if vit_feats.ndim != 3 or vit_feats.shape[1] < 2:
            raise ValueError(f"Unexpected ViT token shape: {vit_feats.shape}")
        projected = self.vit_proj(vit_feats)
        vit_cls = projected[:, :1, :]
        vit_patches = projected[:, 1:, :]
        return vit_cls, vit_patches

    def forward_features(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run both branches + cross-attention gated fusion and return fused vector."""
        cnn_tokens = self.extract_cnn_tokens(x)
        vit_cls, vit_patches = self.extract_vit_tokens(x)
        fused, aux = self.fusion(
            cnn_tokens=cnn_tokens,
            vit_cls=vit_cls,
            vit_patches=vit_patches,
            return_attention=return_attention,
        )
        return fused, aux

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        fused, aux = self.forward_features(x, return_attention=return_aux)
        logits = self.classifier(fused)
        if return_aux:
            aux["fused_embedding"] = fused
            return logits, aux
        return logits

    def get_parameter_groups(
        self,
        base_lr: float = 4e-4,
        backbone_lr_multiplier: float = 0.15,
        weight_decay: float = 1e-3,
    ) -> list[dict[str, Any]]:
        """Separate pretrained CNN/ViT backbone parameters from new projection/fusion/head layers."""
        bb_decay, bb_no_decay = [], []
        head_decay, head_no_decay = [], []

        backbone_modules = (self.cnn_backbone, self.vit_backbone)
        for mod in backbone_modules:
            for name, param in mod.named_parameters():
                if not param.requires_grad:
                    continue
                if param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
                    bb_no_decay.append(param)
                else:
                    bb_decay.append(param)

        new_modules = (self.cnn_proj, self.vit_proj, self.fusion, self.classifier)
        for mod in new_modules:
            for name, param in mod.named_parameters():
                if not param.requires_grad:
                    continue
                if param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
                    head_no_decay.append(param)
                else:
                    head_decay.append(param)

        if self.cnn_pos_embed.requires_grad:
            head_no_decay.append(self.cnn_pos_embed)

        bb_lr = float(base_lr) * float(backbone_lr_multiplier)
        return [
            {"params": bb_decay, "lr": bb_lr, "weight_decay": float(weight_decay)},
            {"params": bb_no_decay, "lr": bb_lr, "weight_decay": 0.0},
            {"params": head_decay, "lr": float(base_lr), "weight_decay": float(weight_decay)},
            {"params": head_no_decay, "lr": float(base_lr), "weight_decay": 0.0},
        ]


def build_hybrid_model(cfg: dict[str, Any], pretrained: bool | None = None) -> HybridCNNViT:
    """Instantiate HybridCNNViT from project configuration dictionary."""
    m_cfg = cfg["model"]
    d_cfg = cfg["data"]
    use_pretrained = bool(m_cfg.get("pretrained", True)) if pretrained is None else bool(pretrained)
    return HybridCNNViT(
        cnn_backbone=str(m_cfg.get("cnn_backbone", "efficientnet_b0")),
        vit_backbone=str(m_cfg.get("vit_backbone", "vit_small_patch16_224")),
        num_classes=int(d_cfg.get("num_classes", 8)),
        pretrained=use_pretrained,
        embed_dim=int(m_cfg.get("embed_dim", 256)),
        num_attention_heads=int(m_cfg.get("num_attention_heads", 4)),
        dropout=float(m_cfg.get("dropout", 0.30)),
        drop_path=float(m_cfg.get("drop_path", 0.10)),
    )

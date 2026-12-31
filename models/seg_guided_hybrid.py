"""Proposed Segmentation-Guided Hybrid CNN-Vision Transformer Architecture.

Integrates:
  1. Shared-weight EfficientNet-B0 CNN branch processing BOTH:
       - Original full-context ultrasound image (I_orig)
       - Tumor-focused representation from Attention U-Net predicted mask (I_tumor)
  2. ViT-S/16 (vit_small_patch16_224) global context branch processing I_orig.
  3. Spatial Tumor-Context Gating + Bidirectional Cross-Attention Fusion
     (CNN-orig, CNN-tumor, and ViT streams adaptively weighted via learned gates).
  4. MC-Dropout-compatible classification head for 8-class ovarian tumor diagnosis.
"""

from __future__ import annotations

from typing import Any

import timm
import torch
import torch.nn as nn

from preprocessing.tumor_focus import build_tumor_focused_tensor, predict_tumor_mask_tensor


class SegGuidedTriStreamFusion(nn.Module):
    """Cross-attention + learned tri-stream gating for (CNN-orig, CNN-tumor, ViT-orig)."""

    def __init__(self, embed_dim: int = 256, num_heads: int = 4, dropout: float = 0.25) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)

        # Learned gate balancing original vs tumor-focused CNN spatial tokens
        self.cnn_view_gate = nn.Sequential(
            nn.Linear(self.embed_dim * 2, self.embed_dim),
            nn.GELU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.Sigmoid(),
        )
        self.norm_cnn_ctx = nn.LayerNorm(self.embed_dim)

        # Cross-attention: fused CNN spatial tokens query ViT global patch tokens
        self.cnn_to_vit_attn = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            dropout=float(dropout) * 0.5,
            batch_first=True,
        )
        # Cross-attention: ViT [CLS] queries tumor-focused CNN tokens directly
        self.vit_to_tumor_attn = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            dropout=float(dropout) * 0.5,
            batch_first=True,
        )
        # Cross-attention: ViT [CLS] queries context-gated CNN tokens
        self.vit_to_ctx_attn = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            dropout=float(dropout) * 0.5,
            batch_first=True,
        )

        self.norm_cnn_cross = nn.LayerNorm(self.embed_dim)
        self.norm_vit_cross = nn.LayerNorm(self.embed_dim)

        # Adaptive tri-stream softmax gate over [orig_cnn, tumor_cnn, vit_global]
        self.stream_gate = nn.Sequential(
            nn.Linear(self.embed_dim * 3, self.embed_dim),
            nn.GELU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(self.embed_dim, 3),
        )
        self.interaction_proj = nn.Sequential(
            nn.Linear(self.embed_dim * 3, self.embed_dim),
            nn.GELU(),
            nn.Dropout(p=float(dropout)),
        )
        self.out_norm = nn.LayerNorm(self.embed_dim)

    def forward(
        self,
        cnn_orig_tokens: torch.Tensor,
        cnn_tumor_tokens: torch.Tensor,
        vit_cls: torch.Tensor,
        vit_patches: torch.Tensor,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # 1. Context-preserving token gating between original & tumor-focused CNN maps
        view_pair = torch.cat([cnn_orig_tokens, cnn_tumor_tokens], dim=-1)
        tumor_alpha = self.cnn_view_gate(view_pair)  # (B, 49, D)
        cnn_ctx_tokens = self.norm_cnn_ctx(tumor_alpha * cnn_tumor_tokens + (1.0 - tumor_alpha) * cnn_orig_tokens)

        # 2. Bidirectional Cross-Attention
        cnn_cross, cnn_to_vit_w = self.cnn_to_vit_attn(
            query=cnn_ctx_tokens,
            key=vit_patches,
            value=vit_patches,
            need_weights=return_attention,
            average_attn_weights=True,
        )
        cnn_ctx_enriched = self.norm_cnn_cross(cnn_ctx_tokens + cnn_cross)

        vit_from_tumor, vit_to_tumor_w = self.vit_to_tumor_attn(
            query=vit_cls,
            key=cnn_tumor_tokens,
            value=cnn_tumor_tokens,
            need_weights=return_attention,
            average_attn_weights=True,
        )
        vit_from_ctx, vit_to_ctx_w = self.vit_to_ctx_attn(
            query=vit_cls,
            key=cnn_ctx_tokens,
            value=cnn_ctx_tokens,
            need_weights=return_attention,
            average_attn_weights=True,
        )
        vit_enriched = self.norm_vit_cross(vit_cls + 0.5 * (vit_from_tumor + vit_from_ctx)).squeeze(1)

        # 3. Tri-stream adaptive weighting: [CNN-orig, CNN-tumor, ViT-global]
        orig_pooled = cnn_orig_tokens.mean(dim=1)
        tumor_pooled = cnn_tumor_tokens.mean(dim=1)
        ctx_pooled = cnn_ctx_enriched.mean(dim=1)

        stacked_streams = torch.stack([orig_pooled, tumor_pooled, vit_enriched], dim=1)  # (B, 3, D)
        concat_streams = torch.cat([orig_pooled, tumor_pooled, vit_enriched], dim=-1)  # (B, 3D)
        stream_weights = torch.softmax(self.stream_gate(concat_streams), dim=-1)  # (B, 3)

        gated_sum = (stacked_streams * stream_weights.unsqueeze(-1)).sum(dim=1)  # (B, D)
        fused = self.out_norm(gated_sum + 0.5 * ctx_pooled + self.interaction_proj(concat_streams))

        aux: dict[str, torch.Tensor] = {
            "stream_weights": stream_weights,  # [w_cnn_orig, w_cnn_tumor, w_vit_orig]
            "tumor_token_gate_mean": tumor_alpha.mean(dim=(1, 2)),
        }
        if return_attention:
            if cnn_to_vit_w is not None:
                aux["cnn_to_vit_attn"] = cnn_to_vit_w
            if vit_to_tumor_w is not None:
                aux["vit_to_tumor_attn"] = vit_to_tumor_w
            if vit_to_ctx_w is not None:
                aux["vit_to_ctx_attn"] = vit_to_ctx_w
        return fused, aux


class SegGuidedHybridCNNViT(nn.Module):
    """Proposed Segmentation-Guided Hybrid CNN-ViT model for Trust XAI Ovary 2.0."""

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

        # Shared-weight CNN encoder (applied to both I_orig and I_tumor)
        self.cnn_backbone = timm.create_model(
            cnn_backbone,
            pretrained=pretrained,
            num_classes=0,
            drop_rate=0.0,
            drop_path_rate=float(drop_path),
        )
        # Global ViT encoder (applied to I_orig to preserve full anatomical context)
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

        # Learnable spatial positional embedding (7x7 = 49) + view-type embeddings
        num_cnn_tokens = 49
        self.cnn_pos_embed = nn.Parameter(torch.zeros(1, num_cnn_tokens, self.embed_dim))
        self.orig_view_embed = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.tumor_view_embed = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        nn.init.trunc_normal_(self.cnn_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.orig_view_embed, std=0.02)
        nn.init.trunc_normal_(self.tumor_view_embed, std=0.02)

        self.fusion = SegGuidedTriStreamFusion(
            embed_dim=self.embed_dim,
            num_heads=int(num_attention_heads),
            dropout=float(dropout),
        )

        # MC-Dropout compatible classification head
        self.classifier = nn.Sequential(
            nn.Dropout(p=float(dropout)),
            nn.Linear(self.embed_dim, self.embed_dim // 2),
            nn.GELU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(self.embed_dim // 2, self.num_classes),
        )

    def _extract_cnn_tokens(self, x: torch.Tensor, view_embed: torch.Tensor) -> torch.Tensor:
        feat_map = self.cnn_backbone.forward_features(x)
        if feat_map.ndim == 4:
            tokens = feat_map.flatten(2).transpose(1, 2)
        elif feat_map.ndim == 3:
            tokens = feat_map
        else:
            raise ValueError(f"Unexpected CNN feature shape: {feat_map.shape}")
        projected = self.cnn_proj(tokens)
        if projected.shape[1] == self.cnn_pos_embed.shape[1]:
            projected = projected + self.cnn_pos_embed
        return projected + view_embed

    def _extract_vit_tokens(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        vit_feats = self.vit_backbone.forward_features(x)
        if vit_feats.ndim != 3 or vit_feats.shape[1] < 2:
            raise ValueError(f"Unexpected ViT token shape: {vit_feats.shape}")
        projected = self.vit_proj(vit_feats)
        return projected[:, :1, :], projected[:, 1:, :]

    def forward_features(
        self,
        orig_image: torch.Tensor,
        tumor_image: torch.Tensor,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        cnn_orig = self._extract_cnn_tokens(orig_image, self.orig_view_embed)
        cnn_tumor = self._extract_cnn_tokens(tumor_image, self.tumor_view_embed)
        vit_cls, vit_patches = self._extract_vit_tokens(orig_image)
        fused, aux = self.fusion(
            cnn_orig_tokens=cnn_orig,
            cnn_tumor_tokens=cnn_tumor,
            vit_cls=vit_cls,
            vit_patches=vit_patches,
            return_attention=return_attention,
        )
        return fused, aux

    def forward(
        self,
        orig_image: torch.Tensor,
        tumor_image: torch.Tensor,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        fused, aux = self.forward_features(orig_image, tumor_image, return_attention=return_aux)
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
        """Differential LRs for pretrained backbones vs new projections/fusion/head layers."""
        bb_decay, bb_no_decay = [], []
        head_decay, head_no_decay = [], []

        for mod in (self.cnn_backbone, self.vit_backbone):
            for name, param in mod.named_parameters():
                if not param.requires_grad:
                    continue
                if param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
                    bb_no_decay.append(param)
                else:
                    bb_decay.append(param)

        for mod in (self.cnn_proj, self.vit_proj, self.fusion, self.classifier):
            for name, param in mod.named_parameters():
                if not param.requires_grad:
                    continue
                if param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
                    head_no_decay.append(param)
                else:
                    head_decay.append(param)

        for param in (self.cnn_pos_embed, self.orig_view_embed, self.tumor_view_embed):
            if param.requires_grad:
                head_no_decay.append(param)

        bb_lr = float(base_lr) * float(backbone_lr_multiplier)
        return [
            {"params": bb_decay, "lr": bb_lr, "weight_decay": float(weight_decay)},
            {"params": bb_no_decay, "lr": bb_lr, "weight_decay": 0.0},
            {"params": head_decay, "lr": float(base_lr), "weight_decay": float(weight_decay)},
            {"params": head_no_decay, "lr": float(base_lr), "weight_decay": 0.0},
        ]


def build_seg_guided_hybrid_model(cfg: dict[str, Any], pretrained: bool | None = None) -> SegGuidedHybridCNNViT:
    """Build SegGuidedHybridCNNViT from project config."""
    sg_cfg = cfg["seg_guided_hybrid"]
    d_cfg = cfg["data"]
    use_pretrained = bool(sg_cfg.get("pretrained", True)) if pretrained is None else bool(pretrained)
    return SegGuidedHybridCNNViT(
        cnn_backbone=str(sg_cfg.get("cnn_backbone", "efficientnet_b0")),
        vit_backbone=str(sg_cfg.get("vit_backbone", "vit_small_patch16_224")),
        num_classes=int(d_cfg.get("num_classes", 8)),
        pretrained=use_pretrained,
        embed_dim=int(sg_cfg.get("embed_dim", 256)),
        num_attention_heads=int(sg_cfg.get("num_attention_heads", 4)),
        dropout=float(sg_cfg.get("dropout", 0.30)),
        drop_path=float(sg_cfg.get("drop_path", 0.10)),
    )


def predict_end_to_end(
    seg_model: nn.Module,
    cls_model: SegGuidedHybridCNNViT,
    image_norm_batch: torch.Tensor,
    tumor_focus_cfg: dict[str, Any] | None = None,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Run full pipeline: Attention U-Net -> Tumor-Focused View -> Seg-Guided Hybrid CNN-ViT."""
    tf = tumor_focus_cfg or {}
    pred_probs = predict_tumor_mask_tensor(seg_model, image_norm_batch)
    tumor_list = []
    for i in range(image_norm_batch.size(0)):
        t_img, _ = build_tumor_focused_tensor(
            image_norm_batch[i],
            pred_probs[i],
            mean=mean,
            std=std,
            bg_alpha=float(tf.get("bg_alpha", 0.30)),
            prob_threshold=float(tf.get("prob_threshold", 0.50)),
            context_margin=float(tf.get("context_margin", 0.20)),
            dilate_kernel=int(tf.get("dilate_kernel", 9)),
        )
        tumor_list.append(t_img)
    tumor_batch = torch.stack(tumor_list, dim=0).to(image_norm_batch.device)
    cls_model.eval()
    with torch.no_grad():
        logits, aux = cls_model(image_norm_batch, tumor_batch, return_aux=True)
    return logits, pred_probs, tumor_batch, aux

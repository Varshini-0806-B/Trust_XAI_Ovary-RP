"""Baseline classification architectures (EfficientNet-B0 and ViT-S/16) via timm."""

from __future__ import annotations

from typing import Any

import timm
import torch
import torch.nn as nn


SUPPORTED_BASELINES: dict[str, str] = {
    "efficientnet_b0": "efficientnet_b0",
    "vit_small": "vit_small_patch16_224",
    "vit_small_patch16_224": "vit_small_patch16_224",
}


class BaselineClassifier(nn.Module):
    """Transfer-learning classifier with an explicitly replaced Dropout + Linear head."""

    def __init__(
        self,
        backbone_name: str,
        num_classes: int = 8,
        pretrained: bool = True,
        drop_rate: float = 0.25,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = int(num_classes)

        # Load backbone without its original 1000-class ImageNet head (num_classes=0)
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            drop_rate=0.0,
            drop_path_rate=float(drop_path_rate),
        )
        self.pretrained_cfg: dict[str, Any] = dict(getattr(self.backbone, "pretrained_cfg", {}))
        self.feature_dim = int(self.backbone.num_features)

        # New task-specific classification head for MMOTU 8-class diagnosis
        self.classifier = nn.Sequential(
            nn.Dropout(p=float(drop_rate)),
            nn.Linear(self.feature_dim, self.num_classes),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return pooled backbone representation before the classification head."""
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(x)
        return self.classifier(feats)

    def get_parameter_groups(
        self,
        base_lr: float,
        backbone_lr_multiplier: float = 0.25,
        weight_decay: float = 1e-4,
    ) -> list[dict[str, Any]]:
        """Separate backbone vs newly initialized classification head parameter groups."""
        backbone_decay, backbone_no_decay = [], []
        head_decay, head_no_decay = [], []

        for name, param in self.backbone.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
                backbone_no_decay.append(param)
            else:
                backbone_decay.append(param)

        for name, param in self.classifier.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim <= 1 or name.endswith(".bias"):
                head_no_decay.append(param)
            else:
                head_decay.append(param)

        bb_lr = float(base_lr) * float(backbone_lr_multiplier)
        return [
            {"params": backbone_decay, "lr": bb_lr, "weight_decay": weight_decay},
            {"params": backbone_no_decay, "lr": bb_lr, "weight_decay": 0.0},
            {"params": head_decay, "lr": float(base_lr), "weight_decay": weight_decay},
            {"params": head_no_decay, "lr": float(base_lr), "weight_decay": 0.0},
        ]


def build_baseline_model(
    model_key: str,
    num_classes: int = 8,
    pretrained: bool = True,
    drop_rate: float = 0.25,
    drop_path_rate: float = 0.1,
) -> BaselineClassifier:
    """Instantiate a supported baseline classifier by key."""
    key_norm = model_key.strip().lower()
    if key_norm not in SUPPORTED_BASELINES:
        raise ValueError(f"Unsupported baseline '{model_key}'. Choose from {sorted(SUPPORTED_BASELINES.keys())}.")
    timm_name = SUPPORTED_BASELINES[key_norm]
    return BaselineClassifier(
        backbone_name=timm_name,
        num_classes=num_classes,
        pretrained=pretrained,
        drop_rate=drop_rate,
        drop_path_rate=drop_path_rate,
    )

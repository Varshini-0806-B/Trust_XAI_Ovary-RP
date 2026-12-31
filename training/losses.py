"""Segmentation loss functions: Soft Dice Loss, BCEWithLogits, and Combined Dice + BCE."""

from __future__ import annotations

import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """Per-sample Soft Dice loss operating on raw segmentation logits."""

    def __init__(self, smooth: float = 1e-6) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.ndim == 3:
            targets = targets.unsqueeze(1)
        targets = targets.float()
        probs = torch.sigmoid(logits)

        probs_flat = probs.reshape(probs.size(0), -1)
        targets_flat = targets.reshape(targets.size(0), -1)

        intersection = (probs_flat * targets_flat).sum(dim=1)
        denom = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)
        dice_score = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        return (1.0 - dice_score).mean()


class CombinedDiceBCELoss(nn.Module):
    """Weighted combination of Binary Cross-Entropy (with logits) and Soft Dice loss."""

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        pos_weight: float | None = None,
        smooth: float = 1e-6,
    ) -> None:
        super().__init__()
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        weight_tensor = torch.tensor([float(pos_weight)], dtype=torch.float32) if pos_weight is not None else None
        self.register_buffer("pos_weight_buf", weight_tensor)
        self.bce = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight_buf)
        self.dice = DiceLoss(smooth=smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        if targets.ndim == 3:
            targets = targets.unsqueeze(1)
        targets_f = targets.float()

        bce_val = self.bce(logits, targets_f)
        dice_val = self.dice(logits, targets_f)
        total = self.bce_weight * bce_val + self.dice_weight * dice_val
        components = {
            "total_loss": float(total.detach().item()),
            "bce_loss": float(bce_val.detach().item()),
            "dice_loss": float(dice_val.detach().item()),
        }
        return total, components

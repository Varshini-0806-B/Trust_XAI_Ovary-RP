"""Attention U-Net architecture for ovarian tumor segmentation.

Reference:
    Oktay et al., "Attention U-Net: Learning Where to Look for the Pancreas" (MIDL 2018).
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Double 3x3 convolution block with BatchNorm and ReLU."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        layers.extend(
            [
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AttentionGate(nn.Module):
    """Additive soft attention gate filtering encoder skip features using decoder gating."""

    def __init__(self, gate_channels: int, skip_channels: int, inter_channels: int) -> None:
        super().__init__()
        inter = max(1, inter_channels)
        self.W_g = nn.Sequential(
            nn.Conv2d(gate_channels, inter, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(inter),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(skip_channels, inter, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(inter),
        )
        self.psi = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(inter, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g1 = self.W_g(gate)
        x1 = self.W_x(skip)
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode="bilinear", align_corners=False)
        alpha = self.psi(g1 + x1)
        return skip * alpha, alpha


class UpAttentionBlock(nn.Module):
    """Decoder upsampling block with Attention Gate on skip connection."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.attention = AttentionGate(
            gate_channels=out_channels,
            skip_channels=skip_channels,
            inter_channels=max(out_channels // 2, 8),
        )
        self.conv = ConvBlock(out_channels + skip_channels, out_channels, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_up = self.up(x)
        if x_up.shape[2:] != skip.shape[2:]:
            x_up = F.interpolate(x_up, size=skip.shape[2:], mode="bilinear", align_corners=False)
        attended_skip, alpha = self.attention(gate=x_up, skip=skip)
        merged = torch.cat([x_up, attended_skip], dim=1)
        return self.conv(merged), alpha


class AttentionUNet(nn.Module):
    """Configurable 5-stage (or N-stage) Attention U-Net for binary medical segmentation."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        features: Sequence[int] = (16, 32, 64, 128, 256),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if len(features) < 3:
            raise ValueError("AttentionUNet requires at least 3 feature stages.")

        self.features = list(features)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder stages (all except bottleneck)
        self.encoders = nn.ModuleList()
        prev_ch = in_channels
        for idx, ch in enumerate(self.features[:-1]):
            stage_drop = dropout * 0.5 if idx >= len(self.features) - 2 else 0.0
            self.encoders.append(ConvBlock(prev_ch, ch, dropout=stage_drop))
            prev_ch = ch

        # Bottleneck stage
        self.bottleneck = ConvBlock(prev_ch, self.features[-1], dropout=dropout)

        # Decoder stages with Attention Gates
        self.decoders = nn.ModuleList()
        rev_features = list(reversed(self.features))
        for idx in range(len(rev_features) - 1):
            in_ch = rev_features[idx]
            out_ch = rev_features[idx + 1]
            stage_drop = dropout * 0.5 if idx == 0 else 0.0
            self.decoders.append(UpAttentionBlock(in_ch, skip_channels=out_ch, out_channels=out_ch, dropout=stage_drop))

        # Final 1x1 segmentation head (outputs logits)
        self.head = nn.Conv2d(self.features[0], out_channels, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        return_attention_maps: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        skips: list[torch.Tensor] = []
        cur = x
        for enc in self.encoders:
            cur = enc(cur)
            skips.append(cur)
            cur = self.pool(cur)

        cur = self.bottleneck(cur)

        attention_maps: list[torch.Tensor] = []
        for dec, skip in zip(self.decoders, reversed(skips)):
            cur, alpha = dec(cur, skip)
            if return_attention_maps:
                attention_maps.append(alpha)

        logits = self.head(cur)
        if return_attention_maps:
            return logits, attention_maps
        return logits

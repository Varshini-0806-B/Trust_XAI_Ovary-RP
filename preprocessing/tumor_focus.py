"""Tumor-focused image representation builder using predicted Attention U-Net masks.

Constructs a context-preserving tumor-focused view (I_tumor) from a predicted
soft probability mask M_prob in [0, 1] without ever touching ground-truth masks.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def compute_context_bbox(
    prob_mask: np.ndarray,
    prob_threshold: float = 0.5,
    context_margin: float = 0.20,
    min_fg_ratio: float = 0.005,
    max_fg_ratio: float = 0.85,
) -> tuple[int, int, int, int] | None:
    """Compute expanded lesion bounding box (y1, x1, y2, x2) or None for full-image fallback.

    Falls back to None (full frame) when predicted foreground area is below
    `min_fg_ratio` (empty/tiny noisy mask) or above `max_fg_ratio` (already full frame).
    """
    h, w = prob_mask.shape[:2]
    fg = prob_mask >= prob_threshold
    fg_ratio = float(fg.mean())
    if fg_ratio < min_fg_ratio or fg_ratio > max_fg_ratio:
        return None

    ys, xs = np.where(fg)
    if len(ys) == 0 or len(xs) == 0:
        return None

    y_min, y_max = int(ys.min()), int(ys.max()) + 1
    x_min, x_max = int(xs.min()), int(xs.max()) + 1
    box_h = max(1, y_max - y_min)
    box_w = max(1, x_max - x_min)

    pad_y = max(8, int(round(box_h * context_margin)))
    pad_x = max(8, int(round(box_w * context_margin)))

    y1 = max(0, y_min - pad_y)
    y2 = min(h, y_max + pad_y)
    x1 = max(0, x_min - pad_x)
    x2 = min(w, x_max + pad_x)

    # Ensure crop is large enough to preserve boundary context
    if (y2 - y1) < 24 or (x2 - x1) < 24:
        return None
    return y1, x1, y2, x2


def build_tumor_focused_numpy(
    image_rgb: np.ndarray,
    prob_mask: np.ndarray,
    bg_alpha: float = 0.30,
    prob_threshold: float = 0.50,
    context_margin: float = 0.20,
    dilate_kernel: int = 9,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Create context-preserving tumor-focused RGB uint8 image from predicted mask.

    1. Smoothly dilates/blurs predicted probability mask to retain lesion boundary rim.
    2. Crops around predicted lesion bounding box + 20% context margin (falling back
       to full frame when mask is empty/tiny/near-full) and resizes back to (H, W).
    3. Attenuates background outside the lesion rim to `bg_alpha` (default 30%),
       suppressing scanner text/bezels while preserving surrounding stromal context.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got {image_rgb.shape}")
    h, w = image_rgb.shape[:2]
    if prob_mask.shape[:2] != (h, w):
        raise ValueError(f"Mask shape {prob_mask.shape} does not match image shape {(h, w)}")

    prob_f = np.clip(prob_mask.astype(np.float32), 0.0, 1.0)
    k = int(dilate_kernel)
    if k % 2 == 0:
        k += 1
    if k >= 3:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        dilated = cv2.dilate(prob_f, kernel)
        soft_mask = cv2.GaussianBlur(dilated, (k, k), sigmaX=0)
        soft_mask = np.maximum(prob_f, soft_mask)
    else:
        soft_mask = prob_f

    bbox = compute_context_bbox(
        prob_f,
        prob_threshold=prob_threshold,
        context_margin=context_margin,
    )
    used_crop = bbox is not None
    if bbox is not None:
        y1, x1, y2, x2 = bbox
        img_crop = cv2.resize(image_rgb[y1:y2, x1:x2], (w, h), interpolation=cv2.INTER_LINEAR)
        mask_crop = cv2.resize(soft_mask[y1:y2, x1:x2], (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        img_crop = image_rgb.copy()
        mask_crop = soft_mask

    weight = np.clip(bg_alpha + (1.0 - bg_alpha) * mask_crop, bg_alpha, 1.0)[..., None]
    focused = np.clip(img_crop.astype(np.float32) * weight, 0.0, 255.0).astype(np.uint8)

    meta = {
        "used_roi_crop": used_crop,
        "bbox": list(bbox) if bbox is not None else [0, 0, h, w],
        "pred_fg_ratio": float((prob_f >= prob_threshold).mean()),
    }
    return focused, meta


def build_tumor_focused_tensor(
    image_norm: torch.Tensor,
    prob_mask: torch.Tensor,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    bg_alpha: float = 0.30,
    prob_threshold: float = 0.50,
    context_margin: float = 0.20,
    dilate_kernel: int = 9,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Build normalized (C, H, W) tumor-focused tensor from normalized image & prob mask."""
    mean_t = torch.tensor(mean, dtype=image_norm.dtype, device=image_norm.device).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=image_norm.dtype, device=image_norm.device).view(3, 1, 1)

    img_01 = torch.clamp(image_norm * std_t + mean_t, 0.0, 1.0)
    img_u8 = (img_01.detach().cpu().numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
    prob_np = np.clip(prob_mask.detach().cpu().numpy().astype(np.float32), 0.0, 1.0)

    focused_u8, meta = build_tumor_focused_numpy(
        image_rgb=img_u8,
        prob_mask=prob_np,
        bg_alpha=bg_alpha,
        prob_threshold=prob_threshold,
        context_margin=context_margin,
        dilate_kernel=dilate_kernel,
    )
    focused_01 = torch.from_numpy(focused_u8.transpose(2, 0, 1)).to(dtype=image_norm.dtype, device=image_norm.device) / 255.0
    focused_norm = (focused_01 - mean_t) / std_t
    return focused_norm, meta


def predict_tumor_mask_tensor(
    seg_model: torch.nn.Module,
    image_batch: torch.Tensor,
) -> torch.Tensor:
    """Run Attention U-Net in inference mode and return soft probabilities (B, H, W)."""
    seg_device = next(seg_model.parameters()).device
    x = image_batch.to(seg_device)
    if seg_device.type == "cpu":
        x = x.to(memory_format=torch.channels_last)
    with torch.no_grad():
        logits = seg_model(x)
        if logits.shape[2:] != image_batch.shape[2:]:
            logits = F.interpolate(logits, size=image_batch.shape[2:], mode="bilinear", align_corners=False)
        probs = torch.sigmoid(logits).squeeze(1)
    return probs.to(image_batch.device)

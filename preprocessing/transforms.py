"""Configurable medical ultrasound preprocessing and Albumentations pipelines."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
from PIL import Image
import torch


def load_and_validate_image(image_path: str | Path, min_std: float = 2.0) -> np.ndarray:
    """Load an image file, normalize mode (grayscale/RGBA/etc.) to RGB uint8, and validate quality."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path) as img:
        # Handle grayscale ('L', 'I;16'), paletted ('P'), or RGBA consistently -> 3-channel RGB
        if img.mode not in {"RGB", "L", "RGBA", "LA", "P"}:
            rgb_img = img.convert("RGB")
        else:
            rgb_img = img.convert("RGB")
        arr = np.asarray(rgb_img, dtype=np.uint8)

    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 8 or arr.shape[1] < 8:
        raise ValueError(f"Invalid image shape {arr.shape} for {path}")
    if float(np.std(arr)) < min_std:
        raise ValueError(f"Low-information/flat image (std={np.std(arr):.3f} < {min_std}) at {path}")

    return arr


def load_and_validate_mask(
    mask_path: str | Path,
    expected_hw: tuple[int, int] | None = None,
) -> np.ndarray:
    """Load a segmentation mask and convert to strict binary {0, 1} uint8 HxW array."""
    path = Path(mask_path)
    if not path.exists():
        raise FileNotFoundError(f"Mask file not found: {path}")

    with Image.open(path) as mask_img:
        gray = mask_img.convert("L")
        raw = np.asarray(gray, dtype=np.uint8)

    if raw.ndim != 2:
        raise ValueError(f"Expected 2D mask, got {raw.shape} for {path}")
    if expected_hw is not None and raw.shape != expected_hw:
        raise ValueError(
            f"Image-mask dimension mismatch for {path}: mask={raw.shape}, expected={expected_hw}"
        )

    binary = (raw > 0).astype(np.uint8)
    return binary


def apply_speckle_reduction(
    image_rgb: np.ndarray,
    method: str = "bilateral",
    kernel_size: int = 5,
) -> np.ndarray:
    """Apply edge-preserving despeckling to ultrasound RGB image only (never to masks)."""
    k = int(kernel_size)
    if k % 2 == 0:
        k += 1

    chosen = method.strip().lower()
    if chosen == "bilateral":
        return cv2.bilateralFilter(image_rgb, d=k, sigmaColor=35.0, sigmaSpace=35.0)
    if chosen == "median":
        return cv2.medianBlur(image_rgb, ksize=k)
    raise ValueError(f"Unsupported speckle reduction method '{method}'. Use 'bilateral' or 'median'.")


def apply_clahe(
    image_rgb: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) on LAB luminance channel."""
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid_size[0]), int(tile_grid_size[1])),
    )
    l_eq = clahe.apply(l_chan)
    merged = cv2.merge((l_eq, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def preprocess_image(image_rgb: np.ndarray, data_cfg: dict[str, Any]) -> np.ndarray:
    """Run configurable intensity preprocessing (speckle reduction, CLAHE) on an RGB image."""
    prep_cfg = data_cfg.get("preprocessing", {})
    out = image_rgb

    if prep_cfg.get("use_speckle_reduction", False):
        out = apply_speckle_reduction(
            out,
            method=str(prep_cfg.get("speckle_method", "bilateral")),
            kernel_size=int(prep_cfg.get("speckle_kernel_size", 5)),
        )

    if prep_cfg.get("use_clahe", False):
        tile = prep_cfg.get("clahe_tile_grid_size", [8, 8])
        out = apply_clahe(
            out,
            clip_limit=float(prep_cfg.get("clahe_clip_limit", 2.0)),
            tile_grid_size=(int(tile[0]), int(tile[1])),
        )

    return out


def _build_resize_transforms(image_size: int, resize_mode: str) -> list[A.BasicTransform]:
    """Build deterministic resize transforms with INTER_NEAREST for masks."""
    mode = resize_mode.strip().lower()
    if mode == "direct":
        return [
            A.Resize(
                height=image_size,
                width=image_size,
                interpolation=cv2.INTER_AREA,
                mask_interpolation=cv2.INTER_NEAREST,
                p=1.0,
            )
        ]
    if mode == "letterbox":
        return [
            A.LongestMaxSize(
                max_size=image_size,
                interpolation=cv2.INTER_AREA,
                mask_interpolation=cv2.INTER_NEAREST,
                p=1.0,
            ),
            A.PadIfNeeded(
                min_height=image_size,
                min_width=image_size,
                position="center",
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=0,
                p=1.0,
            ),
        ]
    raise ValueError(f"Unsupported resize_mode '{resize_mode}'. Use 'direct' or 'letterbox'.")


def build_transforms(
    data_cfg: dict[str, Any],
    split: str = "train",
    include_tensor: bool = True,
) -> A.Compose:
    """Create Albumentations transform pipeline for 'train', 'val', or 'test'.

    Validation and test splits never receive stochastic augmentation.
    Masks receive identical geometric transforms with INTER_NEAREST interpolation
    and never receive intensity transforms.
    """
    split_norm = split.strip().lower()
    if split_norm not in {"train", "val", "test"}:
        raise ValueError(f"Invalid split '{split}'. Expected 'train', 'val', or 'test'.")

    image_size = int(data_cfg.get("image_size", 224))
    prep_cfg = data_cfg.get("preprocessing", {})
    aug_cfg = data_cfg.get("augmentation", {})
    resize_mode = str(prep_cfg.get("resize_mode", "direct"))
    mean = tuple(float(x) for x in prep_cfg.get("normalize_mean", [0.485, 0.456, 0.406]))
    std = tuple(float(x) for x in prep_cfg.get("normalize_std", [0.229, 0.224, 0.225]))

    ops: list[A.BasicTransform] = []
    ops.extend(_build_resize_transforms(image_size=image_size, resize_mode=resize_mode))

    if split_norm == "train" and bool(aug_cfg.get("enabled", True)):
        crop_prob = float(aug_cfg.get("random_resized_crop_prob", 0.0))
        if crop_prob > 0.0:
            crop_scale = tuple(float(x) for x in aug_cfg.get("random_resized_crop_scale", [0.85, 1.0]))
            ops.append(
                A.RandomResizedCrop(
                    size=(image_size, image_size),
                    scale=crop_scale,
                    ratio=(0.9, 1.1),
                    interpolation=cv2.INTER_LINEAR,
                    mask_interpolation=cv2.INTER_NEAREST,
                    p=crop_prob,
                )
            )

        h_prob = float(aug_cfg.get("horizontal_flip_prob", 0.5))
        if h_prob > 0.0:
            ops.append(A.HorizontalFlip(p=h_prob))

        v_prob = float(aug_cfg.get("vertical_flip_prob", 0.0))
        if v_prob > 0.0:
            ops.append(A.VerticalFlip(p=v_prob))

        affine_prob = float(aug_cfg.get("affine_prob", 0.7))
        if affine_prob > 0.0:
            rot = float(aug_cfg.get("rotation_limit", 15))
            scale_lim = tuple(float(x) for x in aug_cfg.get("scale_limit", [0.90, 1.10]))
            trans_lim = tuple(float(x) for x in aug_cfg.get("translate_limit", [-0.05, 0.05]))
            ops.append(
                A.Affine(
                    scale=scale_lim,
                    translate_percent=trans_lim,
                    rotate=(-rot, rot),
                    interpolation=cv2.INTER_LINEAR,
                    mask_interpolation=cv2.INTER_NEAREST,
                    border_mode=cv2.BORDER_CONSTANT,
                    fill=0,
                    fill_mask=0,
                    p=affine_prob,
                )
            )

        bc_prob = float(aug_cfg.get("brightness_contrast_prob", 0.5))
        if bc_prob > 0.0:
            ops.append(
                A.RandomBrightnessContrast(
                    brightness_limit=float(aug_cfg.get("brightness_limit", 0.12)),
                    contrast_limit=float(aug_cfg.get("contrast_limit", 0.12)),
                    p=bc_prob,
                )
            )

    if include_tensor:
        ops.append(A.Normalize(mean=mean, std=std))
        ops.append(ToTensorV2())

    return A.Compose(ops)


def denormalize_tensor(
    image_tensor: torch.Tensor,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Convert normalized (C, H, W) tensor back to displayable uint8 (H, W, C) RGB array."""
    arr = image_tensor.detach().cpu().numpy().transpose(1, 2, 0)
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    restored = (arr * std_arr + mean_arr) * 255.0
    return np.clip(restored, 0, 255).astype(np.uint8)

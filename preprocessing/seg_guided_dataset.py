"""PyTorch Dataset returning (orig_image, tumor_focused_image, label) from predicted masks.

Strictly uses Attention U-Net predicted probability masks (pred_mask_rel_path),
never ground-truth segmentation masks, for both training and test-time evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from preprocessing.dataset import compute_class_weights
from preprocessing.transforms import (
    build_transforms,
    load_and_validate_image,
    preprocess_image,
)
from preprocessing.tumor_focus import build_tumor_focused_numpy
from utils.io_utils import get_project_root
from utils.reproducibility import get_torch_generator, seed_worker


def load_predicted_prob_mask(mask_path: Path, expected_hw: tuple[int, int]) -> np.ndarray:
    """Load grayscale [0..255] predicted probability mask PNG as float32 [0.0..1.0] HxW."""
    if not mask_path.exists():
        raise FileNotFoundError(f"Predicted mask not found: {mask_path}")
    with Image.open(mask_path) as m_img:
        arr = np.asarray(m_img.convert("L"), dtype=np.float32) / 255.0
    if arr.shape != expected_hw:
        import cv2
        arr = cv2.resize(arr, (expected_hw[1], expected_hw[0]), interpolation=cv2.INTER_LINEAR)
    return np.clip(arr, 0.0, 1.0)


class SegGuidedMMOTUDataset(Dataset):
    """Dual-view MMOTU Dataset returning synchronized original + tumor-focused tensors."""

    def __init__(
        self,
        split_source: str | Path | pd.DataFrame,
        data_cfg: dict[str, Any],
        tumor_focus_cfg: dict[str, Any] | None = None,
        split: str = "train",
        project_root: Path | None = None,
        return_metadata: bool = False,
        verify_files: bool = True,
    ) -> None:
        self.project_root = Path(project_root) if project_root is not None else get_project_root()
        self.data_cfg = data_cfg
        self.split = split.strip().lower()
        self.return_metadata = return_metadata
        self.min_std = float(data_cfg.get("preprocessing", {}).get("min_std_threshold", 2.0))
        self.image_size = int(data_cfg.get("image_size", 224))

        tf_cfg = tumor_focus_cfg or {}
        self.bg_alpha = float(tf_cfg.get("bg_alpha", 0.30))
        self.prob_threshold = float(tf_cfg.get("prob_threshold", 0.50))
        self.context_margin = float(tf_cfg.get("context_margin", 0.20))
        self.dilate_kernel = int(tf_cfg.get("dilate_kernel", 9))

        if isinstance(split_source, pd.DataFrame):
            self.df = split_source.reset_index(drop=True).copy()
        else:
            csv_path = Path(split_source)
            if not csv_path.is_absolute():
                csv_path = self.project_root / csv_path
            if not csv_path.exists():
                raise FileNotFoundError(f"Split CSV with predicted masks not found: {csv_path}")
            self.df = pd.read_csv(csv_path)

        if self.df.empty:
            raise ValueError("Split DataFrame is empty.")

        # Synchronized Albumentations transform applied to BOTH image (orig) and mask (pred prob)
        # Note: intensity transforms affect ONLY `image` if built via `additional_targets`.
        # We construct the tumor-focused view AFTER synchronized geometric alignment.
        import albumentations as A
        from albumentations.pytorch import ToTensorV2
        import cv2

        base_tf = build_transforms(data_cfg, split=self.split, include_tensor=False)
        self.geom_and_intensity_tf = base_tf

        prep_cfg = data_cfg.get("preprocessing", {})
        self.mean = tuple(float(x) for x in prep_cfg.get("normalize_mean", [0.485, 0.456, 0.406]))
        self.std = tuple(float(x) for x in prep_cfg.get("normalize_std", [0.229, 0.224, 0.225]))
        self.normalize_to_tensor = A.Compose([A.Normalize(mean=self.mean, std=self.std), ToTensorV2()])
        # For training augmentation, keep mask resized cleanly with linear interpolation for soft probs
        self._cv2 = cv2

        if verify_files:
            self.verify_alignment()

    def verify_alignment(self) -> None:
        required = {"sample_id", "image_rel_path", "pred_mask_rel_path", "class_id"}
        missing = required - set(self.df.columns)
        if missing:
            raise ValueError(f"Missing required columns in SegGuided split table: {sorted(missing)}")

        for idx, row in self.df.iterrows():
            img_path = self.project_root / str(row["image_rel_path"])
            mask_path = self.project_root / str(row["pred_mask_rel_path"])
            if not img_path.exists():
                raise FileNotFoundError(f"Missing image at row {idx}: {img_path}")
            if not mask_path.exists():
                raise FileNotFoundError(f"Missing predicted mask at row {idx}: {mask_path}")
            if img_path.stem != str(row["sample_id"]) or not mask_path.stem.startswith(str(row["sample_id"])):
                raise ValueError(
                    f"Alignment mismatch at row {idx}: sample_id={row['sample_id']}, "
                    f"img={img_path.name}, pred_mask={mask_path.name}"
                )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> Any:
        row = self.df.iloc[index]
        img_path = self.project_root / str(row["image_rel_path"])
        pred_mask_path = self.project_root / str(row["pred_mask_rel_path"])

        raw_img = load_and_validate_image(img_path, min_std=self.min_std)
        prep_img = preprocess_image(raw_img, self.data_cfg)

        # Resize image to 224x224 first so predicted mask (224x224) aligns pixel-for-pixel
        if prep_img.shape[:2] != (self.image_size, self.image_size):
            img_224 = self._cv2.resize(
                prep_img,
                (self.image_size, self.image_size),
                interpolation=self._cv2.INTER_AREA,
            )
        else:
            img_224 = prep_img

        pred_prob_224 = load_predicted_prob_mask(pred_mask_path, expected_hw=(self.image_size, self.image_size))

        # Apply identical geometric (+ image-only intensity) transforms to image and predicted mask
        transformed = self.geom_and_intensity_tf(image=img_224, mask=pred_prob_224)
        orig_u8 = transformed["image"]
        aligned_prob = np.clip(np.asarray(transformed["mask"], dtype=np.float32), 0.0, 1.0)

        tumor_u8, focus_meta = build_tumor_focused_numpy(
            image_rgb=orig_u8,
            prob_mask=aligned_prob,
            bg_alpha=self.bg_alpha,
            prob_threshold=self.prob_threshold,
            context_margin=self.context_margin,
            dilate_kernel=self.dilate_kernel,
        )

        orig_t = self.normalize_to_tensor(image=orig_u8)["image"].float()
        tumor_t = self.normalize_to_tensor(image=tumor_u8)["image"].float()
        label_t = torch.tensor(int(row["class_id"]), dtype=torch.long)

        if self.return_metadata:
            return {
                "orig_image": orig_t,
                "tumor_image": tumor_t,
                "label": label_t,
                "pred_mask": torch.from_numpy(aligned_prob).float(),
                "sample_id": str(row["sample_id"]),
                "class_name": str(row.get("class_name", "")),
                "image_rel_path": str(row["image_rel_path"]),
                "pred_mask_rel_path": str(row["pred_mask_rel_path"]),
                "used_roi_crop": bool(focus_meta["used_roi_crop"]),
                "pred_fg_ratio": float(focus_meta["pred_fg_ratio"]),
            }

        return orig_t, tumor_t, label_t


def build_seg_guided_dataloaders(
    cfg: dict[str, Any],
    return_metadata: bool = False,
    project_root: Path | None = None,
) -> dict[str, DataLoader]:
    """Build deterministic train/val/test DataLoaders using predicted Attention U-Net masks."""
    root = Path(project_root) if project_root is not None else get_project_root()
    data_cfg = cfg["data"]
    sg_cfg = cfg["seg_guided_hybrid"]
    train_cfg = sg_cfg["training"]
    tf_cfg = sg_cfg.get("tumor_focus", {})
    seed = int(cfg["project"]["seed"])
    splits_dir = root / data_cfg.get("splits_dir", "dataset/splits")

    batch_size = int(train_cfg.get("batch_size", 16))
    num_workers = int(data_cfg.get("num_workers", 0))
    pin_memory = bool(data_cfg.get("pin_memory", False))

    datasets: dict[str, SegGuidedMMOTUDataset] = {}
    for split_name in ("train", "val", "test"):
        split_csv = splits_dir / f"otu2d_{split_name}_with_pred_masks.csv"
        datasets[split_name] = SegGuidedMMOTUDataset(
            split_source=split_csv,
            data_cfg=data_cfg,
            tumor_focus_cfg=tf_cfg,
            split=split_name,
            project_root=root,
            return_metadata=return_metadata,
            verify_files=True,
        )

    generator = get_torch_generator(seed)
    loaders: dict[str, DataLoader] = {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=seed_worker,
            generator=generator,
            drop_last=False,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=seed_worker,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=seed_worker,
        ),
    }
    return loaders


__all__ = [
    "SegGuidedMMOTUDataset",
    "build_seg_guided_dataloaders",
    "compute_class_weights",
    "load_predicted_prob_mask",
]

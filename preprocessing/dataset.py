"""PyTorch Dataset and DataLoader implementations for MMOTU Ovarian Ultrasound."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from preprocessing.transforms import (
    build_transforms,
    load_and_validate_image,
    load_and_validate_mask,
    preprocess_image,
)
from utils.io_utils import get_project_root
from utils.reproducibility import get_torch_generator, seed_worker

VALID_TASKS = {"classification", "segmentation", "multitask"}


class MMOTUDataset(Dataset):
    """PyTorch Dataset for MMOTU classification, segmentation, and image-mask pairs."""

    def __init__(
        self,
        split_source: str | Path | pd.DataFrame,
        data_cfg: dict[str, Any],
        split: str = "train",
        task: str = "multitask",
        project_root: Path | None = None,
        transform: Any | None = None,
        return_metadata: bool = False,
        verify_files: bool = True,
    ) -> None:
        if task not in VALID_TASKS:
            raise ValueError(f"Unsupported task '{task}'. Choose from {sorted(VALID_TASKS)}.")

        self.project_root = Path(project_root) if project_root is not None else get_project_root()
        self.data_cfg = data_cfg
        self.split = split.strip().lower()
        self.task = task
        self.return_metadata = return_metadata
        self.min_std = float(data_cfg.get("preprocessing", {}).get("min_std_threshold", 2.0))

        if isinstance(split_source, pd.DataFrame):
            self.df = split_source.reset_index(drop=True).copy()
        else:
            csv_path = Path(split_source)
            if not csv_path.is_absolute():
                csv_path = self.project_root / csv_path
            if not csv_path.exists():
                raise FileNotFoundError(f"Split CSV not found: {csv_path}")
            self.df = pd.read_csv(csv_path)

        if self.df.empty:
            raise ValueError("Split DataFrame is empty.")

        self.transform = transform if transform is not None else build_transforms(data_cfg, split=self.split)
        if verify_files:
            self.verify_alignment()

    def verify_alignment(self) -> None:
        """Verify that every row references existing image/mask files with matching IDs and valid labels."""
        required_cols = {"sample_id", "image_rel_path", "class_id"}
        if self.task in {"segmentation", "multitask"}:
            required_cols.add("binary_mask_rel_path")
        missing_cols = required_cols - set(self.df.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns in split table: {sorted(missing_cols)}")

        num_classes = int(self.data_cfg.get("num_classes", 8))
        for idx, row in self.df.iterrows():
            img_path = self.project_root / str(row["image_rel_path"])
            if not img_path.exists():
                raise FileNotFoundError(f"Missing image at row {idx}: {img_path}")

            if self.task in {"classification", "multitask"}:
                cid = int(row["class_id"])
                if cid < 0 or cid >= num_classes:
                    raise ValueError(f"Invalid class_id {cid} at row {idx} (expected 0..{num_classes - 1})")

            if self.task in {"segmentation", "multitask"}:
                mask_rel = str(row["binary_mask_rel_path"])
                mask_path = self.project_root / mask_rel
                if not mask_path.exists():
                    raise FileNotFoundError(f"Missing mask at row {idx}: {mask_path}")
                if Path(img_path).stem != str(row["sample_id"]) or not mask_path.stem.startswith(str(row["sample_id"])):
                    raise ValueError(
                        f"Sample ID mismatch at row {idx}: sample_id={row['sample_id']}, "
                        f"img={img_path.name}, mask={mask_path.name}"
                    )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> Any:
        row = self.df.iloc[index]
        img_path = self.project_root / str(row["image_rel_path"])
        image_rgb = load_and_validate_image(img_path, min_std=self.min_std)
        image_rgb = preprocess_image(image_rgb, self.data_cfg)

        need_mask = self.task in {"segmentation", "multitask"}
        if need_mask:
            mask_path = self.project_root / str(row["binary_mask_rel_path"])
            mask_bin = load_and_validate_mask(mask_path, expected_hw=image_rgb.shape[:2])
            transformed = self.transform(image=image_rgb, mask=mask_bin)
            image_tensor = transformed["image"].float()
            mask_raw = transformed["mask"]
            mask_tensor = (
                mask_raw.long()
                if isinstance(mask_raw, torch.Tensor)
                else torch.as_tensor(mask_raw, dtype=torch.long)
            )
            # Guard binary values {0, 1} after any geometric transform
            mask_tensor = (mask_tensor > 0).long()
        else:
            transformed = self.transform(image=image_rgb)
            image_tensor = transformed["image"].float()
            mask_tensor = None

        label_tensor = torch.tensor(int(row["class_id"]), dtype=torch.long)

        if self.return_metadata:
            payload: dict[str, Any] = {
                "image": image_tensor,
                "sample_id": str(row["sample_id"]),
                "class_name": str(row.get("class_name", "")),
                "image_rel_path": str(row["image_rel_path"]),
            }
            if self.task in {"classification", "multitask"}:
                payload["label"] = label_tensor
            if need_mask and mask_tensor is not None:
                payload["mask"] = mask_tensor
                payload["binary_mask_rel_path"] = str(row["binary_mask_rel_path"])
            return payload

        if self.task == "classification":
            return image_tensor, label_tensor
        if self.task == "segmentation":
            return image_tensor, mask_tensor
        return image_tensor, mask_tensor, label_tensor


def compute_class_weights(train_df: pd.DataFrame, num_classes: int = 8) -> torch.Tensor:
    """Compute balanced inverse-frequency class weights normalized to mean=1.0."""
    counts = np.bincount(train_df["class_id"].astype(int).to_numpy(), minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    raw_weights = len(train_df) / (num_classes * counts)
    normalized = raw_weights / raw_weights.mean()
    return torch.tensor(normalized, dtype=torch.float32)


def build_dataloaders(
    cfg: dict[str, Any],
    task: str = "multitask",
    return_metadata: bool = False,
    project_root: Path | None = None,
) -> dict[str, DataLoader]:
    """Build deterministic train, val, and test PyTorch DataLoaders from split CSVs."""
    root = Path(project_root) if project_root is not None else get_project_root()
    data_cfg = cfg["data"]
    seed = int(cfg["project"]["seed"])
    splits_dir = root / data_cfg.get("splits_dir", "dataset/splits")

    batch_size = int(data_cfg.get("batch_size", 16))
    num_workers = int(data_cfg.get("num_workers", 0))
    pin_memory = bool(data_cfg.get("pin_memory", False))
    use_weighted_sampler = bool(data_cfg.get("use_weighted_sampler", False))

    datasets: dict[str, MMOTUDataset] = {}
    for split_name in ("train", "val", "test"):
        split_csv = splits_dir / f"otu2d_{split_name}.csv"
        datasets[split_name] = MMOTUDataset(
            split_source=split_csv,
            data_cfg=data_cfg,
            split=split_name,
            task=task,
            project_root=root,
            return_metadata=return_metadata,
            verify_files=True,
        )

    loaders: dict[str, DataLoader] = {}
    generator = get_torch_generator(seed)

    train_sampler = None
    train_shuffle = True
    if use_weighted_sampler:
        train_df = datasets["train"].df
        cls_weights = compute_class_weights(train_df, num_classes=int(data_cfg.get("num_classes", 8)))
        sample_weights = cls_weights[torch.tensor(train_df["class_id"].astype(int).to_numpy(), dtype=torch.long)]
        train_sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
            generator=generator,
        )
        train_shuffle = False

    loaders["train"] = DataLoader(
        datasets["train"],
        batch_size=batch_size,
        shuffle=train_shuffle,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=False,
    )

    for split_name in ("val", "test"):
        loaders[split_name] = DataLoader(
            datasets[split_name],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=seed_worker,
        )

    return loaders

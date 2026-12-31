"""Verification tests for preprocessing, augmentation, splitting, and DataLoaders."""

from __future__ import annotations

from pathlib import Path
import random
import tempfile

import numpy as np
import pandas as pd
from PIL import Image
import torch

from preprocessing.create_splits import verify_no_cross_split_leakage
from preprocessing.dataset import MMOTUDataset, build_dataloaders, compute_class_weights
from preprocessing.transforms import (
    apply_clahe,
    apply_speckle_reduction,
    build_transforms,
    load_and_validate_image,
    load_and_validate_mask,
    preprocess_image,
)
from utils.io_utils import get_project_root, load_config, load_json


def test_grayscale_and_rgb_image_loading_and_quality_checks() -> None:
    """Verify grayscale/RGBA images convert cleanly to 3-channel RGB and blank images fail."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        gray = np.tile(np.arange(0, 64, dtype=np.uint8), (64, 1))
        gray_path = tmp_dir / "gray.png"
        Image.fromarray(gray, mode="L").save(gray_path)

        rgb = load_and_validate_image(gray_path)
        assert rgb.shape == (64, 64, 3)
        assert rgb.dtype == np.uint8

        flat_path = tmp_dir / "flat.png"
        Image.fromarray(np.zeros((64, 64), dtype=np.uint8), mode="L").save(flat_path)
        try:
            load_and_validate_image(flat_path, min_std=2.0)
            raised = False
        except ValueError:
            raised = True
        assert raised


def test_clahe_and_speckle_reduction_and_mask_loading() -> None:
    """Verify CLAHE, despeckling, and strict {0, 1} mask loading with dimension check."""
    cfg = load_config()
    data_cfg = cfg["data"]
    root = get_project_root()
    train_df = pd.read_csv(root / data_cfg["splits_dir"] / "otu2d_train.csv")
    row = train_df.iloc[0]

    img = load_and_validate_image(root / row["image_rel_path"])
    mask = load_and_validate_mask(root / row["binary_mask_rel_path"], expected_hw=img.shape[:2])

    assert mask.shape == img.shape[:2]
    assert set(np.unique(mask).tolist()).issubset({0, 1})

    clahe_img = apply_clahe(img)
    bilat_img = apply_speckle_reduction(img, method="bilateral", kernel_size=5)
    median_img = apply_speckle_reduction(img, method="median", kernel_size=5)
    prep_img = preprocess_image(img, data_cfg)

    for arr in (clahe_img, bilat_img, median_img, prep_img):
        assert arr.shape == img.shape
        assert arr.dtype == np.uint8


def test_augmentation_sync_and_val_determinism() -> None:
    """Verify training augmentation preserves binary masks and val/test are strictly deterministic."""
    cfg = load_config()
    data_cfg = cfg["data"]
    root = get_project_root()
    row = pd.read_csv(root / data_cfg["splits_dir"] / "otu2d_val.csv").iloc[0]

    img = preprocess_image(load_and_validate_image(root / row["image_rel_path"]), data_cfg)
    mask = load_and_validate_mask(root / row["binary_mask_rel_path"], expected_hw=img.shape[:2])

    val_tf = build_transforms(data_cfg, split="val", include_tensor=True)
    out1 = val_tf(image=img, mask=mask)
    out2 = val_tf(image=img, mask=mask)
    assert torch.allclose(out1["image"], out2["image"])
    assert torch.equal(out1["mask"], out2["mask"])
    assert out1["image"].shape == (3, 224, 224)
    assert out1["mask"].shape == (224, 224)
    assert set(torch.unique(out1["mask"]).tolist()).issubset({0, 1})

    # Train transform must keep masks strictly binary {0, 1} even after rotation/scaling
    train_tf = build_transforms(data_cfg, split="train", include_tensor=True)
    for seed in (1, 2, 3):
        random.seed(seed)
        np.random.seed(seed)
        aug_out = train_tf(image=img, mask=mask)
        assert aug_out["image"].shape == (3, 224, 224)
        assert aug_out["mask"].shape == (224, 224)
        assert set(torch.unique(aug_out["mask"]).tolist()).issubset({0, 1})

    # Verify intensity-only brightness/contrast leaves mask untouched
    tf_no_geom = build_transforms(
        {
            **data_cfg,
            "augmentation": {
                "enabled": True,
                "horizontal_flip_prob": 0.0,
                "vertical_flip_prob": 0.0,
                "affine_prob": 0.0,
                "random_resized_crop_prob": 0.0,
                "brightness_contrast_prob": 1.0,
                "brightness_limit": 0.2,
                "contrast_limit": 0.2,
            },
        },
        split="train",
        include_tensor=True,
    )
    random.seed(99)
    np.random.seed(99)
    out_bc = tf_no_geom(image=img, mask=mask)
    assert torch.equal(out_bc["mask"], out1["mask"])
    assert not torch.allclose(out_bc["image"], out1["image"])


def test_dataset_splits_integrity_and_zero_leakage() -> None:
    """Verify 70/15/15 splits, class coverage, zero overlap, and zero cross-split near-dups."""
    cfg = load_config()
    root = get_project_root()
    splits_dir = root / cfg["data"]["splits_dir"]

    all_df = pd.read_csv(splits_dir / "otu2d_all_splits.csv")
    train_df = pd.read_csv(splits_dir / "otu2d_train.csv")
    val_df = pd.read_csv(splits_dir / "otu2d_val.csv")
    test_df = pd.read_csv(splits_dir / "otu2d_test.csv")
    meta = load_json(splits_dir / "split_metadata.json")

    assert len(train_df) + len(val_df) + len(test_df) == len(all_df) == 1469
    assert 0.68 <= len(train_df) / len(all_df) <= 0.72
    assert 0.14 <= len(val_df) / len(all_df) <= 0.16
    assert 0.14 <= len(test_df) / len(all_df) <= 0.16

    # All 8 classes present in each split
    for part in (train_df, val_df, test_df):
        assert set(part["class_id"].unique().tolist()) == set(range(8))

    audit = verify_no_cross_split_leakage(all_df, dhash_threshold=int(cfg["data"]["near_duplicate_dhash_threshold"]))
    assert audit["sample_overlaps_count"] == 0
    assert audit["group_overlaps_count"] == 0
    assert audit["cross_split_near_duplicates_count"] == 0
    assert meta["leakage_audit"]["cross_split_near_duplicates_count"] == 0


def test_dataset_modes_and_dataloaders() -> None:
    """Verify classification, segmentation, and multitask Dataset + DataLoader output shapes."""
    cfg = load_config()
    root = get_project_root()
    data_cfg = cfg["data"]
    val_csv = root / data_cfg["splits_dir"] / "otu2d_val.csv"

    # Test alignment and all three task modes on subset
    val_sub = pd.read_csv(val_csv).head(6)
    cls_ds = MMOTUDataset(val_sub, data_cfg=data_cfg, split="val", task="classification", project_root=root)
    seg_ds = MMOTUDataset(val_sub, data_cfg=data_cfg, split="val", task="segmentation", project_root=root)
    multi_ds = MMOTUDataset(
        val_sub, data_cfg=data_cfg, split="val", task="multitask", project_root=root, return_metadata=True
    )

    x_cls, y_cls = cls_ds[0]
    assert x_cls.shape == (3, 224, 224) and x_cls.dtype == torch.float32
    assert y_cls.dtype == torch.long and 0 <= int(y_cls) < 8

    x_seg, m_seg = seg_ds[0]
    assert x_seg.shape == (3, 224, 224)
    assert m_seg.shape == (224, 224) and m_seg.dtype == torch.long
    assert set(torch.unique(m_seg).tolist()).issubset({0, 1})

    item = multi_ds[0]
    assert item["image"].shape == (3, 224, 224)
    assert item["mask"].shape == (224, 224)
    assert item["sample_id"] == str(val_sub.iloc[0]["sample_id"])
    assert Path(item["image_rel_path"]).stem == Path(item["binary_mask_rel_path"]).stem.replace("_binary", "")

    # Verify full build_dataloaders runs alignment across all 1,469 samples and yields proper batches
    loaders = build_dataloaders(cfg, task="multitask", project_root=root)
    assert set(loaders.keys()) == {"train", "val", "test"}

    imgs, masks, labels = next(iter(loaders["val"]))
    assert imgs.shape == (data_cfg["batch_size"], 3, 224, 224)
    assert masks.shape == (data_cfg["batch_size"], 224, 224)
    assert labels.shape == (data_cfg["batch_size"],)

    weights = compute_class_weights(pd.read_csv(root / data_cfg["splits_dir"] / "otu2d_train.csv"), num_classes=8)
    assert weights.shape == (8,)
    assert torch.isclose(weights.mean(), torch.tensor(1.0), atol=1e-5)

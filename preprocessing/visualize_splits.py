"""Visualize Train/Val/Test split distributions and training augmentations."""

from __future__ import annotations

import argparse
from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocessing.dataset import MMOTUDataset
from preprocessing.transforms import (
    build_transforms,
    denormalize_tensor,
    load_and_validate_image,
    load_and_validate_mask,
    preprocess_image,
)
from preprocessing.visualize_samples import overlay_mask_on_image
from utils.io_utils import ensure_dir, get_project_root, load_config
from utils.logging_utils import setup_logger
from utils.reproducibility import set_seed


def plot_split_distributions(splits_df: pd.DataFrame, output_path: Path) -> None:
    """Plot overall class distribution alongside Train, Validation, and Test split counts."""
    splits = ["train", "val", "test"]
    titles = {
        "train": "Training Split (70%)",
        "val": "Validation Split (15%)",
        "test": "Test Split (15%)",
    }
    colors = {"train": "#2b5c8f", "val": "#e07a5f", "test": "#3d9970"}

    class_meta = (
        splits_df[["class_id", "class_name"]]
        .drop_duplicates()
        .sort_values("class_id")
        .reset_index(drop=True)
    )
    labels = [f"{int(r['class_id'])}: {r['class_name'].replace('_', ' ')}" for _, r in class_meta.iterrows()]
    y_pos = np.arange(len(labels))

    fig, axes = plt.subplots(1, 4, figsize=(22, 5.5), sharey=True)

    # Panel 0: Combined class distribution stacked by split
    left = np.zeros(len(labels), dtype=int)
    for sp in splits:
        sub = splits_df[splits_df["split"] == sp]
        cnts = np.array([int((sub["class_id"] == cid).sum()) for cid in class_meta["class_id"]])
        axes[0].barh(y_pos, cnts, left=left, color=colors[sp], label=f"{sp.title()} (n={len(sub)})")
        left += cnts
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Images")
    axes[0].set_title(f"Overall OTU_2d (n={len(splits_df)})")
    axes[0].legend(loc="lower right", fontsize=8)
    for y, total in enumerate(left):
        axes[0].text(total + 3, y, str(int(total)), va="center", fontsize=8)

    # Panels 1..3: Individual Train, Val, Test split distributions
    for idx, sp in enumerate(splits, start=1):
        ax = axes[idx]
        sub = splits_df[splits_df["split"] == sp]
        cnts = np.array([int((sub["class_id"] == cid).sum()) for cid in class_meta["class_id"]])
        pcts = 100.0 * cnts / max(1, len(sub))
        ax.barh(y_pos, cnts, color=colors[sp])
        ax.set_xlabel("Images")
        ax.set_title(f"{titles[sp]} (n={len(sub)})")
        ax.set_xlim(0, max(1, int(cnts.max() * 1.28)))
        for y, (cnt, pct) in enumerate(zip(cnts, pcts)):
            ax.text(cnt + max(0.5, 0.02 * cnts.max()), y, f"{cnt} ({pct:.1f}%)", va="center", fontsize=8)

    fig.suptitle("MMOTU OTU_2d Leakage-Safe Stratified Group Splits", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_augmented_samples(cfg: dict, project_root: Path, output_path: Path, num_samples: int = 3) -> None:
    """Plot preprocessed baseline vs 3 training augmentations and synchronized masks."""
    data_cfg = cfg["data"]
    train_csv = project_root / data_cfg["splits_dir"] / "otu2d_train.csv"
    train_df = pd.read_csv(train_csv)

    # Pick diverse representative classes
    chosen = train_df.drop_duplicates(subset=["class_id"]).head(num_samples).reset_index(drop=True)
    mean = tuple(float(x) for x in data_cfg["preprocessing"]["normalize_mean"])
    std = tuple(float(x) for x in data_cfg["preprocessing"]["normalize_std"])

    val_ds = MMOTUDataset(
        split_source=chosen,
        data_cfg=data_cfg,
        split="val",
        task="multitask",
        project_root=project_root,
        return_metadata=True,
        verify_files=False,
    )
    train_transform = build_transforms(data_cfg, split="train", include_tensor=True)

    # Columns: Original Preprocessed Overlay | Aug 1 Overlay | Aug 1 Mask | Aug 2 Overlay | Aug 3 Overlay
    fig, axes = plt.subplots(len(chosen), 5, figsize=(18, 3.6 * len(chosen)), squeeze=False)
    headers = [
        "Preprocessed (224x224)\n+ Ground-Truth Mask",
        "Train Aug #1\n(Image + Mask Overlay)",
        "Train Aug #1\n(Transformed Mask)",
        "Train Aug #2\n(Image + Mask Overlay)",
        "Train Aug #3\n(Image + Mask Overlay)",
    ]

    for row_idx, row in chosen.iterrows():
        base_item = val_ds[row_idx]
        base_img = denormalize_tensor(base_item["image"], mean=mean, std=std)
        base_mask = base_item["mask"].numpy().astype(np.uint8)
        base_overlay = overlay_mask_on_image(base_img, base_mask)

        raw_img = preprocess_image(
            load_and_validate_image(project_root / row["image_rel_path"]),
            data_cfg,
        )
        raw_mask = load_and_validate_mask(
            project_root / row["binary_mask_rel_path"],
            expected_hw=raw_img.shape[:2],
        )

        aug_overlays = []
        aug1_mask_vis = None
        for aug_i in range(3):
            set_seed(1000 + row_idx * 10 + aug_i, deterministic=False)
            random.seed(1000 + row_idx * 10 + aug_i)
            out = train_transform(image=raw_img, mask=raw_mask)
            aug_img = denormalize_tensor(out["image"], mean=mean, std=std)
            aug_mask = (out["mask"].numpy() > 0).astype(np.uint8)
            aug_overlays.append(overlay_mask_on_image(aug_img, aug_mask))
            if aug_i == 0:
                aug1_mask_vis = aug_mask * 255

        panels = [base_overlay, aug_overlays[0], aug1_mask_vis, aug_overlays[1], aug_overlays[2]]
        cmaps = [None, None, "gray", None, None]

        for col_idx, (panel, cmap) in enumerate(zip(panels, cmaps)):
            ax = axes[row_idx, col_idx]
            ax.imshow(panel, cmap=cmap)
            if row_idx == 0:
                ax.set_title(headers[col_idx], fontsize=9.5, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(
                    f"{row['image_filename']}\n{row['class_name'].replace('_', ' ')}",
                    fontsize=8.5,
                    rotation=0,
                    labelpad=55,
                    va="center",
                )
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Training-Only Ultrasound Augmentations & Synchronized Mask Transformations", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize splits and augmented samples.")
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config.")
    args = parser.parse_args()

    project_root = get_project_root()
    cfg = load_config(args.config)
    logger = setup_logger("visualize_splits", log_dir=project_root / cfg["paths"]["logs"])

    splits_csv = project_root / cfg["data"]["splits_dir"] / "otu2d_all_splits.csv"
    if not splits_csv.exists():
        raise FileNotFoundError(f"Split file not found: {splits_csv}. Run create_splits.py first.")

    splits_df = pd.read_csv(splits_csv)
    figures_dir = ensure_dir(project_root / cfg["paths"]["results_figures"])

    split_fig = figures_dir / "mmotu_split_distributions.png"
    aug_fig = figures_dir / "mmotu_augmented_samples.png"

    plot_split_distributions(splits_df, split_fig)
    plot_augmented_samples(cfg, project_root, aug_fig)
    logger.info("Saved visualizations: %s and %s", split_fig, aug_fig)


if __name__ == "__main__":
    main()

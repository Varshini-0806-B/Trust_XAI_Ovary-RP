"""Generate sample visualizations for the MMOTU Ovarian Ultrasound Dataset.

Produces figures inside results/figures/:
  - mmotu_class_distribution.png
  - mmotu_class_examples_grid.png
  - mmotu_segmentation_overlays.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from utils.io_utils import ensure_dir, get_project_root
from utils.logging_utils import setup_logger


def plot_class_distribution(catalog_df: pd.DataFrame, output_path: Path) -> None:
    """Plot class counts for OTU_2d and OTU_3d side-by-side."""
    subsets = sorted(catalog_df["subset"].unique())
    fig, axes = plt.subplots(1, len(subsets), figsize=(7 * len(subsets), 5), squeeze=False)

    for idx, subset in enumerate(subsets):
        ax = axes[0, idx]
        sub_df = catalog_df[catalog_df["subset"] == subset]
        counts = (
            sub_df.groupby(["class_id", "class_name", "official_split"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
            .sort_values("class_id")
        )
        labels = [f"{int(cid)}: {name.replace('_', ' ')}" for cid, name in zip(counts["class_id"], counts["class_name"])]
        y_pos = np.arange(len(labels))
        train_vals = counts["train"].to_numpy() if "train" in counts.columns else np.zeros(len(labels), dtype=int)
        val_vals = counts["val"].to_numpy() if "val" in counts.columns else np.zeros(len(labels), dtype=int)

        ax.barh(y_pos, train_vals, color="#2b5c8f", label="Train (official)")
        ax.barh(y_pos, val_vals, left=train_vals, color="#e07a5f", label="Val (official)")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Number of Images")
        ax.set_title(f"{subset} Class Distribution (n={len(sub_df)})")
        ax.legend(loc="lower right", fontsize=8)
        for y, (tr, va) in enumerate(zip(train_vals, val_vals)):
            total = int(tr + va)
            ax.text(total + max(1, int(0.01 * (train_vals + val_vals).max())), y, str(total), va="center", fontsize=8)

    fig.suptitle("MMOTU Ovarian Tumor Ultrasound Dataset — Class Distribution", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def overlay_mask_on_image(image_arr: np.ndarray, binary_mask_arr: np.ndarray) -> np.ndarray:
    """Create a red translucent overlay + bright contour of the lesion mask."""
    overlay = image_arr.astype(np.float32).copy()
    fg = binary_mask_arr > 0
    overlay[fg, 0] = 0.65 * overlay[fg, 0] + 0.35 * 255.0
    overlay[fg, 1] = 0.65 * overlay[fg, 1]
    overlay[fg, 2] = 0.65 * overlay[fg, 2]
    return np.clip(overlay, 0, 255).astype(np.uint8)


def plot_class_examples_grid(catalog_df: pd.DataFrame, project_root: Path, output_path: Path) -> None:
    """Display one representative image + overlay for every class in OTU_2d."""
    target_df = catalog_df[catalog_df["subset"] == "OTU_2d"]
    if target_df.empty:
        target_df = catalog_df

    classes = sorted(target_df["class_id"].dropna().unique())
    ncols = 4
    nrows = int(np.ceil(len(classes) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4.2 * nrows), squeeze=False)

    for idx, cid in enumerate(classes):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        candidates = target_df[(target_df["class_id"] == cid) & (target_df["binary_mask_ok"])]
        row = candidates.iloc[0] if not candidates.empty else target_df[target_df["class_id"] == cid].iloc[0]

        img = np.asarray(Image.open(project_root / row["image_rel_path"]).convert("RGB"))
        if row["binary_mask_rel_path"]:
            mask = np.asarray(Image.open(project_root / row["binary_mask_rel_path"]).convert("L"))
            vis = overlay_mask_on_image(img, mask)
        else:
            vis = img

        ax.imshow(vis)
        ax.set_title(
            f"Class {int(cid)}: {row['class_name'].replace('_', ' ')}\n({row['subset']}/{row['image_filename']})",
            fontsize=9.5,
        )
        ax.axis("off")

    for empty_idx in range(len(classes), nrows * ncols):
        r, c = divmod(empty_idx, ncols)
        axes[r, c].axis("off")

    fig.suptitle("MMOTU Representative Samples & Ground-Truth Lesion Overlays (All 8 Classes)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_segmentation_overlays(catalog_df: pd.DataFrame, project_root: Path, output_path: Path) -> None:
    """Plot 4-column panels: Original Image, Binary Mask, Semantic Color Mask, Overlay."""
    samples: list[pd.Series] = []
    for subset in sorted(catalog_df["subset"].unique()):
        sub = catalog_df[(catalog_df["subset"] == subset) & (catalog_df["binary_mask_ok"])]
        if sub.empty:
            continue
        chosen = sub.drop_duplicates(subset=["class_id"]).head(3 if subset == "OTU_2d" else 2)
        for _, row in chosen.iterrows():
            samples.append(row)

    if not samples:
        raise RuntimeError("No valid image-mask pairs available to visualize.")

    fig, axes = plt.subplots(len(samples), 4, figsize=(15, 3.4 * len(samples)), squeeze=False)
    col_titles = ["Original Ultrasound", "Ground-Truth Binary Mask", "Semantic Class Mask", "Image + Mask Overlay"]

    for r, row in enumerate(samples):
        img = np.asarray(Image.open(project_root / row["image_rel_path"]).convert("RGB"))
        bin_mask = np.asarray(Image.open(project_root / row["binary_mask_rel_path"]).convert("L"))
        sem_mask = (
            np.asarray(Image.open(project_root / row["semantic_mask_rel_path"]).convert("RGB"))
            if row["semantic_mask_rel_path"]
            else np.zeros_like(img)
        )
        # Boost visibility of low-intensity palette colors (e.g., 64 -> 255) for display only
        sem_vis = np.clip(sem_mask.astype(np.int32) * 3, 0, 255).astype(np.uint8)
        overlay = overlay_mask_on_image(img, bin_mask)

        panels = [img, (bin_mask > 0).astype(np.uint8) * 255, sem_vis, overlay]
        cmaps = [None, "gray", None, None]

        for c, (panel, cmap) in enumerate(zip(panels, cmaps)):
            ax = axes[r, c]
            ax.imshow(panel, cmap=cmap)
            if r == 0:
                ax.set_title(col_titles[c], fontsize=10.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel(
                    f"{row['subset']}\n{row['image_filename']}\n{row['class_name'].replace('_', ' ')}",
                    fontsize=8.5,
                    rotation=0,
                    labelpad=55,
                    va="center",
                )
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("MMOTU Image, Segmentation Masks, and Overlay Inspection", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize MMOTU dataset samples and statistics.")
    parser.add_argument(
        "--catalog",
        type=Path,
        default=get_project_root() / "dataset" / "processed" / "mmotu_catalog.csv",
        help="Path to mmotu_catalog.csv generated by inspect_dataset.py",
    )
    args = parser.parse_args()

    project_root = get_project_root()
    logger = setup_logger("visualize_samples", log_dir=project_root / "logs")
    if not args.catalog.exists():
        raise FileNotFoundError(f"Catalog CSV not found: {args.catalog}. Run inspect_dataset.py first.")

    catalog_df = pd.read_csv(args.catalog)
    figures_dir = ensure_dir(project_root / "results" / "figures")

    dist_fig = figures_dir / "mmotu_class_distribution.png"
    grid_fig = figures_dir / "mmotu_class_examples_grid.png"
    overlay_fig = figures_dir / "mmotu_segmentation_overlays.png"

    plot_class_distribution(catalog_df, dist_fig)
    plot_class_examples_grid(catalog_df, project_root, grid_fig)
    plot_segmentation_overlays(catalog_df, project_root, overlay_fig)

    logger.info("Saved figures: %s, %s, %s", dist_fig, grid_fig, overlay_fig)


if __name__ == "__main__":
    main()

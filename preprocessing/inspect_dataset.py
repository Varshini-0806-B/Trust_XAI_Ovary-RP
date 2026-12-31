"""Comprehensive inspection script for the MMOTU Ovarian Ultrasound Dataset.

Inspects raw images, segmentation masks, and classification labels inside
dataset/raw/MMOTU/ (covering OTU_2d and OTU_3d) without duplicating large
image files. Generates:
  - dataset/processed/mmotu_catalog.csv
  - results/tables/mmotu_class_distribution.csv
  - results/tables/mmotu_inspection_report.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from utils.io_utils import ensure_dir, get_project_root, save_json
from utils.logging_utils import setup_logger

# Official MMOTU 8-class definitions from cv516Buaa/MMOTU_DS2Net (mmseg/datasets/mmotu.py)
MMOTU_CLASS_NAMES: dict[int, str] = {
    0: "Chocolate_Cyst",
    1: "Serous_Cystadenoma",
    2: "Teratoma",
    3: "Theca_Cell_Tumor",
    4: "Simple_Cyst",
    5: "Normal_Ovary",
    6: "Mucinous_Cystadenoma",
    7: "High_Grade_Serous_Cystadenoma",
}

MMOTU_PALETTE_TO_CLASS: dict[tuple[int, int, int], int] = {
    (64, 0, 0): 0,
    (0, 64, 0): 1,
    (0, 0, 64): 2,
    (64, 0, 64): 3,
    (64, 64, 0): 4,
    (64, 64, 64): 5,
    (0, 128, 0): 6,
    (0, 0, 128): 7,
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash) for near-duplicate detection."""
    gray = ImageOps.grayscale(image).resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def hamming_distance(a: int, b: int) -> int:
    """Return Hamming distance between two integer bitmasks."""
    return (a ^ b).bit_count()


def parse_cls_file(path: Path) -> dict[str, int]:
    """Parse MMOTU *_cls.txt file mapping filename (or stem) -> class_id."""
    mapping: dict[str, int] = {}
    if not path.exists():
        return mapping
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            filename, class_str = parts[0], parts[1]
            mapping[filename] = int(class_str)
    return mapping


def parse_split_file(path: Path) -> list[str]:
    """Parse MMOTU train.txt / val.txt / trainval.txt list of sample stems."""
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()]


def inspect_subset(subset_dir: Path, project_root: Path, logger: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Inspect a single MMOTU subset directory (OTU_2d or OTU_3d)."""
    subset_name = subset_dir.name
    images_dir = subset_dir / "images"
    ann_dir = subset_dir / "annotations"

    image_files = sorted(
        [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    ) if images_dir.exists() else []

    ann_files = sorted(
        [p for p in ann_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    ) if ann_dir.exists() else []

    train_cls = parse_cls_file(subset_dir / "train_cls.txt")
    val_cls = parse_cls_file(subset_dir / "val_cls.txt")
    train_stems = set(parse_split_file(subset_dir / "train.txt"))
    val_stems = set(parse_split_file(subset_dir / "val.txt"))
    trainval_stems = set(parse_split_file(subset_dir / "trainval.txt"))

    semantic_masks: dict[str, Path] = {}
    binary_masks: dict[str, Path] = {}
    double_binary_masks: dict[str, Path] = {}
    other_masks: list[Path] = []

    for mpath in ann_files:
        stem = mpath.stem
        if stem.endswith("_binary_binary"):
            base = stem[: -len("_binary_binary")]
            double_binary_masks[base] = mpath
        elif stem.endswith("_binary"):
            base = stem[: -len("_binary")]
            binary_masks[base] = mpath
        else:
            semantic_masks[stem] = mpath

    rows: list[dict[str, Any]] = []
    corrupted_files: list[dict[str, str]] = []
    missing_binary_masks: list[str] = []
    missing_semantic_masks: list[str] = []
    missing_labels: list[str] = []
    size_mismatches: list[dict[str, Any]] = []
    empty_binary_masks: list[str] = []
    palette_mismatch_samples: list[dict[str, Any]] = []
    label_split_conflicts: list[str] = []

    image_stems: set[str] = set()
    widths: list[int] = []
    heights: list[int] = []
    modes: Counter[str] = Counter()
    extensions: Counter[str] = Counter()
    binary_pixel_values: set[int] = set()

    for idx_img, img_path in enumerate(image_files, start=1):
        if idx_img % 300 == 0:
            logger.info("%s inspection progress: %d/%d", subset_name, idx_img, len(image_files))
        stem = img_path.stem
        image_stems.add(stem)
        extensions[img_path.suffix.upper()] += 1

        # Classification label lookup
        in_train_cls = img_path.name in train_cls
        in_val_cls = img_path.name in val_cls
        if in_train_cls and in_val_cls:
            label_split_conflicts.append(img_path.name)

        if in_train_cls:
            official_split = "train"
            class_id = train_cls[img_path.name]
        elif in_val_cls:
            official_split = "val"
            class_id = val_cls[img_path.name]
        else:
            official_split = "train" if stem in train_stems else ("val" if stem in val_stems else "unassigned")
            class_id = None
            missing_labels.append(img_path.name)

        class_name = MMOTU_CLASS_NAMES.get(class_id, f"Class_{class_id}") if class_id is not None else "Missing"

        # Verify image integrity
        img_corrupted = False
        width = height = 0
        mode = ""
        file_sha = ""
        dhash_val: int | None = None
        try:
            file_sha = compute_sha256(img_path)
            with Image.open(img_path) as im:
                im.verify()
            with Image.open(img_path) as im:
                width, height = im.size
                mode = im.mode
                _ = np.asarray(im)
                dhash_val = compute_dhash(im)
            widths.append(width)
            heights.append(height)
            modes[mode] += 1
        except Exception as exc:  # noqa: BLE001
            img_corrupted = True
            corrupted_files.append({"file": str(img_path.relative_to(project_root)), "error": str(exc)})

        # Check binary and semantic masks
        bin_mask_path = binary_masks.get(stem)
        sem_mask_path = semantic_masks.get(stem)
        if bin_mask_path is None:
            missing_binary_masks.append(img_path.name)
        if sem_mask_path is None:
            missing_semantic_masks.append(img_path.name)

        bin_ok = False
        fg_ratio = 0.0
        if bin_mask_path is not None:
            try:
                with Image.open(bin_mask_path) as bm:
                    bm.verify()
                with Image.open(bin_mask_path) as bm:
                    bw, bh = bm.size
                    arr = np.asarray(bm)
                    unique_vals = [int(v) for v in np.unique(arr)]
                    binary_pixel_values.update(unique_vals)
                    if not img_corrupted and (bw != width or bh != height):
                        size_mismatches.append(
                            {
                                "image": img_path.name,
                                "image_size": [width, height],
                                "mask": bin_mask_path.name,
                                "mask_size": [bw, bh],
                            }
                        )
                    fg_pixels = int(np.count_nonzero(arr > 0))
                    fg_ratio = fg_pixels / float(arr.size) if arr.size > 0 else 0.0
                    if fg_pixels == 0:
                        empty_binary_masks.append(bin_mask_path.name)
                    bin_ok = True
            except Exception as exc:  # noqa: BLE001
                corrupted_files.append({"file": str(bin_mask_path.relative_to(project_root)), "error": str(exc)})

        sem_palette_classes: list[int] = []
        if sem_mask_path is not None:
            try:
                with Image.open(sem_mask_path) as sm:
                    sm.verify()
                with Image.open(sem_mask_path) as sm:
                    sw, sh = sm.size
                    sarr = np.asarray(sm)
                    if not img_corrupted and (sw != width or sh != height):
                        size_mismatches.append(
                            {
                                "image": img_path.name,
                                "image_size": [width, height],
                                "mask": sem_mask_path.name,
                                "mask_size": [sw, sh],
                            }
                        )
                    if sarr.ndim == 3 and sarr.shape[2] >= 3:
                        packed = (
                            (sarr[:, :, 0].astype(np.uint32) << 16)
                            | (sarr[:, :, 1].astype(np.uint32) << 8)
                            | sarr[:, :, 2].astype(np.uint32)
                        )
                        for val in np.unique(packed):
                            if val == 0:
                                continue
                            rgb = (int((val >> 16) & 0xFF), int((val >> 8) & 0xFF), int(val & 0xFF))
                            if rgb in MMOTU_PALETTE_TO_CLASS:
                                sem_palette_classes.append(MMOTU_PALETTE_TO_CLASS[rgb])
                        if class_id is not None and sem_palette_classes and class_id not in sem_palette_classes:
                            palette_mismatch_samples.append(
                                {
                                    "image": img_path.name,
                                    "cls_label": class_id,
                                    "mask_palette_classes": sem_palette_classes,
                                }
                            )
            except Exception as exc:  # noqa: BLE001
                corrupted_files.append({"file": str(sem_mask_path.relative_to(project_root)), "error": str(exc)})

        rows.append(
            {
                "subset": subset_name,
                "sample_id": stem,
                "image_filename": img_path.name,
                "image_rel_path": str(img_path.relative_to(project_root)).replace("\\", "/"),
                "binary_mask_rel_path": (
                    str(bin_mask_path.relative_to(project_root)).replace("\\", "/") if bin_mask_path else ""
                ),
                "semantic_mask_rel_path": (
                    str(sem_mask_path.relative_to(project_root)).replace("\\", "/") if sem_mask_path else ""
                ),
                "official_split": official_split,
                "class_id": class_id,
                "class_name": class_name,
                "width": width,
                "height": height,
                "mode": mode,
                "foreground_ratio": round(fg_ratio, 6),
                "image_corrupted": img_corrupted,
                "binary_mask_ok": bin_ok,
                "sha256": file_sha,
                "dhash": f"{dhash_val:016x}" if dhash_val is not None else "",
                "_dhash_int": dhash_val,
            }
        )

    # Orphan mask / label checks
    orphan_binary_masks = sorted(set(binary_masks.keys()) - image_stems)
    orphan_semantic_masks = sorted(set(semantic_masks.keys()) - image_stems)
    cls_filenames = set(train_cls.keys()) | set(val_cls.keys())
    existing_filenames = {p.name for p in image_files}
    missing_images_from_cls = sorted(cls_filenames - existing_filenames)

    # Exact duplicate file hashes inside subset
    sha_groups: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        if r["sha256"]:
            sha_groups[r["sha256"]].append(r["image_filename"])
    exact_duplicates = [files for files in sha_groups.values() if len(files) > 1]

    # Near-duplicates via dHash Hamming distance <= 4
    near_duplicates: list[dict[str, Any]] = []
    valid_dhash = [(r["image_filename"], r["_dhash_int"]) for r in rows if r["_dhash_int"] is not None]
    for i in range(len(valid_dhash)):
        name_i, h_i = valid_dhash[i]
        for j in range(i + 1, len(valid_dhash)):
            name_j, h_j = valid_dhash[j]
            dist = hamming_distance(h_i, h_j)
            if dist <= 4:
                near_duplicates.append({"img_a": name_i, "img_b": name_j, "hamming_distance": dist})

    dim_summary = {
        "width_min": int(min(widths)) if widths else 0,
        "width_max": int(max(widths)) if widths else 0,
        "width_median": float(np.median(widths)) if widths else 0.0,
        "height_min": int(min(heights)) if heights else 0,
        "height_max": int(max(heights)) if heights else 0,
        "height_median": float(np.median(heights)) if heights else 0.0,
        "unique_dimensions_count": len({(w, h) for w, h in zip(widths, heights)}),
        "top_5_dimensions": [
            {"size": f"{w}x{h}", "count": cnt}
            for (w, h), cnt in Counter(zip(widths, heights)).most_common(5)
        ],
    }

    summary = {
        "subset": subset_name,
        "total_images": len(image_files),
        "image_extensions": dict(extensions),
        "image_modes": dict(modes),
        "total_annotation_files": len(ann_files),
        "binary_masks_count": len(binary_masks),
        "semantic_masks_count": len(semantic_masks),
        "double_binary_masks_count": len(double_binary_masks),
        "other_masks_count": len(other_masks),
        "binary_mask_pixel_values": sorted(binary_pixel_values),
        "classification_samples": {
            "train_cls_count": len(train_cls),
            "val_cls_count": len(val_cls),
            "total_cls_count": len(train_cls) + len(val_cls),
            "train_txt_count": len(train_stems),
            "val_txt_count": len(val_stems),
            "trainval_txt_count": len(trainval_stems),
            "train_val_cls_overlap": label_split_conflicts,
        },
        "dimensions": dim_summary,
        "corrupted_files_count": len(corrupted_files),
        "corrupted_files": corrupted_files,
        "missing_binary_masks": missing_binary_masks,
        "missing_semantic_masks": missing_semantic_masks,
        "missing_labels": missing_labels,
        "missing_images_from_cls": missing_images_from_cls,
        "orphan_binary_masks": orphan_binary_masks,
        "orphan_semantic_masks": orphan_semantic_masks,
        "size_mismatches": size_mismatches,
        "empty_binary_masks": empty_binary_masks,
        "palette_label_mismatches": palette_mismatch_samples,
        "exact_duplicate_groups": exact_duplicates,
        "near_duplicate_pairs_dhash_le_4": near_duplicates[:50],
        "near_duplicate_pairs_total": len(near_duplicates),
    }

    logger.info(
        "%s | images=%d binary_masks=%d semantic_masks=%d cls=%d corrupted=%d exact_dups=%d near_dups=%d",
        subset_name,
        summary["total_images"],
        summary["binary_masks_count"],
        summary["semantic_masks_count"],
        summary["classification_samples"]["total_cls_count"],
        summary["corrupted_files_count"],
        len(exact_duplicates),
        len(near_duplicates),
    )

    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect MMOTU dataset integrity and statistics.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=get_project_root() / "dataset" / "raw" / "MMOTU",
        help="Path to raw MMOTU directory containing OTU_2d and/or OTU_3d.",
    )
    args = parser.parse_args()

    project_root = get_project_root()
    logger = setup_logger("inspect_dataset", log_dir=project_root / "logs")

    if not args.raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory does not exist: {args.raw_dir}")

    subset_dirs = [d for d in sorted(args.raw_dir.iterdir()) if d.is_dir() and d.name in {"OTU_2d", "OTU_3d"}]
    if not subset_dirs:
        raise FileNotFoundError(f"No OTU_2d or OTU_3d subdirectories found under {args.raw_dir}")

    all_rows: list[dict[str, Any]] = []
    subset_summaries: dict[str, Any] = {}

    for subset_dir in subset_dirs:
        rows, summary = inspect_subset(subset_dir, project_root, logger)
        all_rows.extend(rows)
        subset_summaries[subset_dir.name] = summary

    # Cross-subset duplicate check (between OTU_2d and OTU_3d)
    cross_sha: dict[str, list[str]] = defaultdict(list)
    for r in all_rows:
        if r["sha256"]:
            cross_sha[r["sha256"]].append(f"{r['subset']}/{r['image_filename']}")
    cross_exact_duplicates = [grp for grp in cross_sha.values() if len({g.split("/")[0] for g in grp}) > 1]

    # Save catalog without temporary internal dhash int
    catalog_rows = [{k: v for k, v in r.items() if k != "_dhash_int"} for r in all_rows]
    catalog_df = pd.DataFrame(catalog_rows)
    processed_dir = ensure_dir(project_root / "dataset" / "processed")
    catalog_path = processed_dir / "mmotu_catalog.csv"
    catalog_df.to_csv(catalog_path, index=False)

    # Class distribution table
    dist_df = (
        catalog_df.groupby(["subset", "class_id", "class_name", "official_split"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["subset", "class_id", "official_split"])
    )
    tables_dir = ensure_dir(project_root / "results" / "tables")
    dist_csv_path = tables_dir / "mmotu_class_distribution.csv"
    dist_df.to_csv(dist_csv_path, index=False)

    # Aggregate class distribution summary
    class_totals: dict[str, dict[str, int]] = {}
    for subset_name, sub_df in catalog_df.groupby("subset"):
        counts = sub_df["class_name"].value_counts().to_dict()
        class_totals[str(subset_name)] = {str(k): int(v) for k, v in counts.items()}

    report = {
        "dataset": "MMOTU (Multi-Modality Ovarian Tumor Ultrasound)",
        "raw_dir": str(args.raw_dir),
        "total_images_all_subsets": int(len(catalog_df)),
        "class_names_mapping": MMOTU_CLASS_NAMES,
        "subsets": subset_summaries,
        "class_totals_by_subset": class_totals,
        "cross_subset_exact_duplicates": cross_exact_duplicates,
        "patient_id_detection": {
            "available_in_filenames_or_metadata": False,
            "reason": (
                "Files use sequential integer IDs (e.g., 1.JPG..1469.JPG) and text files "
                "contain only filename and integer class ID without patient or case identifiers."
            ),
        },
        "generated_artifacts": {
            "catalog_csv": str(catalog_path.relative_to(project_root)).replace("\\", "/"),
            "class_distribution_csv": str(dist_csv_path.relative_to(project_root)).replace("\\", "/"),
        },
    }

    report_path = tables_dir / "mmotu_inspection_report.json"
    save_json(report, report_path)
    logger.info("Saved catalog to %s", catalog_path)
    logger.info("Saved class distribution to %s", dist_csv_path)
    logger.info("Saved inspection report to %s", report_path)


if __name__ == "__main__":
    main()

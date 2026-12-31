"""Leakage-safe stratified group splitting for the MMOTU dataset.

Because MMOTU does not include patient identifiers and contains 195 near-duplicate
pairs (dHash Hamming distance <= 4) in OTU_2d, naive random splitting risks
frame-level leakage across train/val/test sets. This script:
  1. Clusters near-duplicate images (dHash <= threshold) via Union-Find.
  2. Performs deterministic stratified group assignment into 70% train / 15% val / 15% test.
  3. Verifies zero sample overlap and zero cross-split near-duplicate pairs.
  4. Saves split CSVs and split_metadata.json under dataset/splits/.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random
from typing import Any

import numpy as np
import pandas as pd

from utils.io_utils import ensure_dir, get_project_root, load_config, save_json
from utils.logging_utils import setup_logger


def build_near_duplicate_groups(df: pd.DataFrame, dhash_threshold: int = 4) -> list[str]:
    """Assign each row a group_id so any pair with dHash <= threshold shares a group."""
    n = len(df)
    hashes = [int(str(h), 16) for h in df["dhash"].tolist()]
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        hi = hashes[i]
        for j in range(i + 1, n):
            if (hi ^ hashes[j]).bit_count() <= dhash_threshold:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    comp_members: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        comp_members[find(idx)].append(idx)

    # Sort components deterministically by lowest numeric/string sample_id
    sample_ids = df["sample_id"].astype(str).tolist()
    sorted_comps = sorted(
        comp_members.values(),
        key=lambda idxs: min(
            (int(sample_ids[k]) if sample_ids[k].isdigit() else 10**9, sample_ids[k]) for k in idxs
        ),
    )

    group_ids = [""] * n
    for g_idx, members in enumerate(sorted_comps):
        gid = f"grp_{g_idx:04d}"
        for m in members:
            group_ids[m] = gid
    return group_ids


def stratified_group_split(
    df: pd.DataFrame,
    ratios: dict[str, float],
    seed: int = 42,
) -> pd.Series:
    """Assign each group_id to train/val/test preserving overall & per-class proportions."""
    splits = ("train", "val", "test")
    total_n = len(df)
    class_totals = Counter(df["class_id"].astype(int).tolist())
    all_classes = sorted(class_totals.keys())

    target_total = {s: ratios[s] * total_n for s in splits}
    target_cls = {s: {c: ratios[s] * class_totals[c] for c in all_classes} for s in splits}

    # Build group descriptors
    groups: list[dict[str, Any]] = []
    for gid, gdf in df.groupby("group_id", sort=True):
        cls_counts = Counter(gdf["class_id"].astype(int).tolist())
        min_cls_freq = min(class_totals[c] for c in cls_counts)
        groups.append(
            {
                "group_id": gid,
                "size": len(gdf),
                "cls_counts": cls_counts,
                "rarest_freq": min_cls_freq,
            }
        )

    rng = random.Random(seed)
    rng.shuffle(groups)
    # Place larger groups and groups with rarest classes first for tighter stratification
    groups.sort(key=lambda g: (-g["size"], g["rarest_freq"]))

    cur_total = {s: 0 for s in splits}
    cur_cls = {s: {c: 0 for c in all_classes} for s in splits}
    group_to_split: dict[str, str] = {}

    for grp in groups:
        best_split = "train"
        best_utility = -float("inf")

        for s in splits:
            # Normalized remaining capacity for total split size (1.0 when empty -> 0.0 when full)
            total_rem = (target_total[s] - cur_total[s]) / max(1.0, target_total[s])
            # Normalized remaining capacity averaged over classes present in this group
            cls_rem = 0.0
            for c, cnt in grp["cls_counts"].items():
                cls_rem += cnt * ((target_cls[s][c] - cur_cls[s][c]) / max(1.0, target_cls[s][c]))
            cls_rem /= max(1, grp["size"])

            # Soft penalty if assigning this group pushes split past its target size
            overflow_pen = 0.0
            if cur_total[s] + grp["size"] > target_total[s] + 1.0:
                overflow_pen = 2.0 * ((cur_total[s] + grp["size"] - target_total[s]) / max(1.0, target_total[s]))

            utility = cls_rem + 0.75 * total_rem - overflow_pen
            if utility > best_utility:
                best_utility = utility
                best_split = s

        group_to_split[grp["group_id"]] = best_split
        cur_total[best_split] += grp["size"]
        for c, cnt in grp["cls_counts"].items():
            cur_cls[best_split][c] += cnt

    return df["group_id"].map(group_to_split)


def verify_no_cross_split_leakage(df: pd.DataFrame, dhash_threshold: int) -> dict[str, Any]:
    """Audit splits to guarantee zero sample overlap, zero group overlap, and zero near-dup leakage."""
    splits_by_sample = defaultdict(set)
    splits_by_group = defaultdict(set)
    for _, row in df.iterrows():
        splits_by_sample[row["sample_id"]].add(row["split"])
        splits_by_group[row["group_id"]].add(row["split"])

    sample_overlaps = [k for k, v in splits_by_sample.items() if len(v) > 1]
    group_overlaps = [k for k, v in splits_by_group.items() if len(v) > 1]

    hashes = [int(str(h), 16) for h in df["dhash"].tolist()]
    split_vals = df["split"].tolist()
    sample_names = df["image_filename"].tolist()

    cross_near_dups: list[dict[str, Any]] = []
    for i in range(len(df)):
        for j in range(i + 1, len(df)):
            if split_vals[i] != split_vals[j]:
                dist = (hashes[i] ^ hashes[j]).bit_count()
                if dist <= dhash_threshold:
                    cross_near_dups.append(
                        {
                            "img_a": sample_names[i],
                            "split_a": split_vals[i],
                            "img_b": sample_names[j],
                            "split_b": split_vals[j],
                            "hamming_distance": dist,
                        }
                    )

    return {
        "sample_overlaps_count": len(sample_overlaps),
        "group_overlaps_count": len(group_overlaps),
        "cross_split_near_duplicates_count": len(cross_near_dups),
        "cross_split_near_duplicates": cross_near_dups,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create leakage-safe train/val/test splits for MMOTU.")
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config file.")
    args = parser.parse_args()

    project_root = get_project_root()
    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])
    data_cfg = cfg["data"]

    logger = setup_logger("create_splits", log_dir=project_root / cfg["paths"]["logs"])
    catalog_path = project_root / data_cfg.get("catalog_path", "dataset/processed/mmotu_catalog.csv")
    if not catalog_path.exists():
        raise FileNotFoundError(f"Catalog CSV not found at {catalog_path}. Run inspect_dataset.py first.")

    catalog_df = pd.read_csv(catalog_path)
    primary_subset = str(data_cfg.get("primary_subset", "OTU_2d"))
    sub_df = catalog_df[catalog_df["subset"] == primary_subset].copy().reset_index(drop=True)
    if sub_df.empty:
        raise ValueError(f"No rows found for primary_subset='{primary_subset}' in {catalog_path}")

    dhash_threshold = int(data_cfg.get("near_duplicate_dhash_threshold", 4))
    ratios = {
        "train": float(data_cfg.get("train_ratio", 0.70)),
        "val": float(data_cfg.get("val_ratio", 0.15)),
        "test": float(data_cfg.get("test_ratio", 0.15)),
    }
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    logger.info(
        "Clustering %s (%d images) with dHash threshold <= %d (seed=%d)",
        primary_subset,
        len(sub_df),
        dhash_threshold,
        seed,
    )
    sub_df["group_id"] = build_near_duplicate_groups(sub_df, dhash_threshold=dhash_threshold)
    sub_df["split"] = stratified_group_split(sub_df, ratios=ratios, seed=seed)

    audit = verify_no_cross_split_leakage(sub_df, dhash_threshold=dhash_threshold)
    if (
        audit["sample_overlaps_count"] > 0
        or audit["group_overlaps_count"] > 0
        or audit["cross_split_near_duplicates_count"] > 0
    ):
        raise RuntimeError(f"Split leakage audit failed: {audit}")

    splits_dir = ensure_dir(project_root / data_cfg.get("splits_dir", "dataset/splits"))
    for split_name in ("train", "val", "test"):
        part_df = sub_df[sub_df["split"] == split_name].sort_values("sample_id").reset_index(drop=True)
        part_df.to_csv(splits_dir / f"otu2d_{split_name}.csv", index=False)

    sub_df.sort_values(["split", "sample_id"]).to_csv(splits_dir / "otu2d_all_splits.csv", index=False)

    # Save OTU_3d separately as external CEUS evaluation cohort (never mixed into OTU_2d train/val/test)
    ext_df = catalog_df[catalog_df["subset"] == "OTU_3d"].copy().reset_index(drop=True)
    if not ext_df.empty:
        ext_df["group_id"] = build_near_duplicate_groups(ext_df, dhash_threshold=dhash_threshold)
        ext_df["split"] = "external_ceus"
        ext_df.to_csv(splits_dir / "otu3d_external.csv", index=False)

    # Build summary metadata
    split_counts = {s: int((sub_df["split"] == s).sum()) for s in ("train", "val", "test")}
    split_pcts = {s: round(100.0 * split_counts[s] / len(sub_df), 2) for s in ("train", "val", "test")}

    per_class_table: dict[str, dict[str, int]] = {}
    for (cid, cname), cdf in sub_df.groupby(["class_id", "class_name"]):
        key = f"{int(cid)}_{cname}"
        per_class_table[key] = {
            "total": int(len(cdf)),
            "train": int((cdf["split"] == "train").sum()),
            "val": int((cdf["split"] == "val").sum()),
            "test": int((cdf["split"] == "test").sum()),
        }

    group_sizes = sub_df.groupby("group_id").size()
    metadata = {
        "dataset": data_cfg.get("dataset_name", "MMOTU"),
        "primary_subset": primary_subset,
        "seed": seed,
        "target_ratios": ratios,
        "actual_counts": split_counts,
        "actual_percentages": split_pcts,
        "total_images": int(len(sub_df)),
        "near_duplicate_grouping": {
            "method": "64-bit dHash connected components",
            "hamming_threshold": dhash_threshold,
            "num_groups": int(sub_df["group_id"].nunique()),
            "multi_image_groups": int((group_sizes > 1).sum()),
            "max_group_size": int(group_sizes.max()),
        },
        "patient_id_limitation": (
            "Original MMOTU files contain no patient IDs; near-duplicate dHash clustering "
            "prevents visually similar same-scan frames from crossing splits."
        ),
        "per_class_distribution": per_class_table,
        "leakage_audit": audit,
        "external_ceus_images": int(len(ext_df)),
    }
    save_json(metadata, splits_dir / "split_metadata.json")

    logger.info("Split counts: %s (%s)", split_counts, split_pcts)
    logger.info(
        "Leakage audit passed: sample_overlaps=%d group_overlaps=%d cross_near_dups=%d",
        audit["sample_overlaps_count"],
        audit["group_overlaps_count"],
        audit["cross_split_near_duplicates_count"],
    )


if __name__ == "__main__":
    main()

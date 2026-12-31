"""Generate predicted tumor segmentation masks using the trained Attention U-Net.

Produces deterministic predicted soft probability masks for train, val, and test
splits WITHOUT ever using ground-truth masks as classification inputs. Also
audits predicted mask quality against ground truth for reporting and saves a
visual verification grid of original vs predicted mask vs tumor-focused view.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch

from evaluation.segmentation_metrics import compute_batch_confusion, metrics_from_confusion
from models.attention_unet import AttentionUNet
from preprocessing.dataset import MMOTUDataset
from preprocessing.transforms import denormalize_tensor
from preprocessing.tumor_focus import build_tumor_focused_numpy, predict_tumor_mask_tensor
from utils.device import inspect_device
from utils.io_utils import ensure_dir, get_project_root, load_config, save_json
from utils.logging_utils import setup_logger
from utils.reproducibility import set_seed


def plot_tumor_focus_examples(samples: list[dict[str, Any]], output_path: Path) -> None:
    """Visualize Original, Attention U-Net Mask Prob, Tumor-Focused Image, and GT Audit Mask."""
    fig, axes = plt.subplots(len(samples), 4, figsize=(15, 3.4 * len(samples)), squeeze=False)
    headers = [
        "Original Preprocessed\n(224x224)",
        "Attention U-Net\nPredicted Mask Prob",
        "Tumor-Focused View\n(ROI Crop + 30% Context)",
        "Ground-Truth Mask\n(Audit Comparison Only)",
    ]

    for r, item in enumerate(samples):
        panels = [item["orig_img"], item["pred_prob"], item["tumor_img"], item["gt_mask"] * 255]
        cmaps = [None, "magma", None, "gray"]
        for c, (panel, cmap) in enumerate(zip(panels, cmaps)):
            ax = axes[r, c]
            ax.imshow(panel, cmap=cmap, vmin=0.0 if cmap == "magma" else None, vmax=1.0 if cmap == "magma" else None)
            if r == 0:
                ax.set_title(headers[c], fontsize=10, fontweight="bold")
            if c == 0:
                ax.set_ylabel(
                    f"[{item['split'].upper()}] {item['sample_id']}.JPG\n{item['class_name'].replace('_', ' ')}\nROI crop={item['used_crop']}\nFG={item['fg_ratio']*100:.1f}%",
                    fontsize=8.2,
                    rotation=0,
                    labelpad=62,
                    va="center",
                )
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "Segmentation-Guided Tumor-Focused Representations (Predicted Attention U-Net Masks)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Attention U-Net predicted masks for splits.")
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Attention U-Net checkpoint.")
    args = parser.parse_args()

    project_root = get_project_root()
    cfg = load_config(args.config)
    set_seed(int(cfg["project"]["seed"]), deterministic=bool(cfg["project"].get("deterministic", True)))
    device_info = inspect_device(
        preferred=str(cfg["device"].get("preferred", "auto")),
        cpu_threads=cfg["device"].get("cpu_threads"),
    )
    device = device_info.device
    logger = setup_logger("generate_pred_masks", log_dir=project_root / cfg["paths"]["logs"])

    ckpt_path = args.checkpoint or (project_root / cfg["paths"]["checkpoints"] / "attention_unet_best.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Attention U-Net checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    seg_cfg = ckpt.get("config", {}).get("segmentation", cfg["segmentation"])
    features = tuple(int(x) for x in seg_cfg.get("features", [16, 32, 64, 128, 256]))
    threshold = float(seg_cfg.get("threshold", 0.5))

    seg_model = AttentionUNet(
        in_channels=int(seg_cfg.get("in_channels", 3)),
        out_channels=int(seg_cfg.get("out_channels", 1)),
        features=features,
        dropout=float(seg_cfg.get("dropout", 0.1)),
    ).to(device)
    seg_model.load_state_dict(ckpt["model_state_dict"])
    if device.type == "cpu":
        seg_model = seg_model.to(memory_format=torch.channels_last)
    seg_model.eval()
    logger.info("Loaded Attention U-Net (%s, epoch=%d)", ckpt_path, int(ckpt["epoch"]))

    data_cfg = cfg["data"]
    splits_dir = project_root / data_cfg["splits_dir"]
    pred_root = ensure_dir(project_root / "dataset" / "processed" / "predicted_masks")
    mean = tuple(float(x) for x in data_cfg["preprocessing"]["normalize_mean"])
    std = tuple(float(x) for x in data_cfg["preprocessing"]["normalize_std"])

    audit_summary: dict[str, Any] = {}
    vis_examples: list[dict[str, Any]] = []

    for split_name in ("train", "val", "test"):
        split_csv = splits_dir / f"otu2d_{split_name}.csv"
        # Use deterministic eval transforms (split="val") so predicted masks align with base 224x224 scans
        ds = MMOTUDataset(
            split_source=split_csv,
            data_cfg=data_cfg,
            split="val",
            task="multitask",
            project_root=project_root,
            return_metadata=True,
            verify_files=True,
        )
        loader = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
        out_dir = ensure_dir(pred_root / split_name)

        tp_list, fp_list, fn_list, tn_list = [], [], [], []
        rel_paths: dict[str, str] = {}
        empty_count = 0
        crop_count = 0

        for batch in loader:
            images = batch["image"]
            gt_masks = batch["mask"]
            probs = predict_tumor_mask_tensor(seg_model, images)

            conf = compute_batch_confusion(probs, gt_masks, threshold=threshold, from_logits=False)
            tp_list.append(conf["tp"])
            fp_list.append(conf["fp"])
            fn_list.append(conf["fn"])
            tn_list.append(conf["tn"])

            probs_np = probs.cpu().numpy()
            gt_np = gt_masks.cpu().numpy().astype(np.uint8)
            for i in range(len(probs_np)):
                sid = str(batch["sample_id"][i])
                prob_u8 = np.clip(np.round(probs_np[i] * 255.0), 0, 255).astype(np.uint8)
                save_path = out_dir / f"{sid}_pred_prob.png"
                Image.fromarray(prob_u8, mode="L").save(save_path)
                rel_paths[sid] = str(save_path.relative_to(project_root)).replace("\\", "/")

                orig_u8 = denormalize_tensor(images[i], mean=mean, std=std)
                tumor_u8, meta = build_tumor_focused_numpy(orig_u8, probs_np[i])
                if meta["used_roi_crop"]:
                    crop_count += 1
                if meta["pred_fg_ratio"] < 0.005:
                    empty_count += 1

                if len([v for v in vis_examples if v["split"] == split_name]) < 2:
                    vis_examples.append(
                        {
                            "split": split_name,
                            "sample_id": sid,
                            "class_name": str(batch["class_name"][i]),
                            "orig_img": orig_u8,
                            "pred_prob": probs_np[i],
                            "tumor_img": tumor_u8,
                            "gt_mask": gt_np[i],
                            "used_crop": meta["used_roi_crop"],
                            "fg_ratio": meta["pred_fg_ratio"],
                        }
                    )

        # Save split CSV with predicted mask relative paths (original split CSVs remain untouched)
        split_df = pd.read_csv(split_csv)
        split_df["pred_mask_rel_path"] = split_df["sample_id"].astype(str).map(rel_paths)
        if split_df["pred_mask_rel_path"].isna().any():
            raise RuntimeError(f"Missing predicted mask paths in {split_name}")
        split_df.to_csv(splits_dir / f"otu2d_{split_name}_with_pred_masks.csv", index=False)

        m = metrics_from_confusion(
            tp=np.concatenate(tp_list),
            fp=np.concatenate(fp_list),
            fn=np.concatenate(fn_list),
            tn=np.concatenate(tn_list),
        )
        m["samples"] = len(ds)
        m["roi_crop_used_count"] = crop_count
        m["empty_or_tiny_mask_fallback_count"] = empty_count
        audit_summary[split_name] = m
        logger.info(
            "Generated predicted masks [%s] (n=%d) | Dice_vs_GT=%.4f | IoU=%.4f | ROI_crops=%d | fallbacks=%d",
            split_name,
            len(ds),
            m["dice"],
            m["iou"],
            crop_count,
            empty_count,
        )

    tables_dir = ensure_dir(project_root / cfg["paths"]["results_tables"])
    figs_dir = ensure_dir(project_root / cfg["paths"]["results_figures"])
    save_json(audit_summary, tables_dir / "predicted_mask_audit.json")
    plot_tumor_focus_examples(vis_examples, figs_dir / "seg_guided_tumor_representations.png")
    logger.info("Saved predicted mask audit and visualization.")


if __name__ == "__main__":
    main()

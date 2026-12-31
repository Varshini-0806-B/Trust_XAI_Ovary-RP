"""Evaluation, prediction saving, and visualization for Attention U-Net segmentation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch

from evaluation.segmentation_metrics import (
    compute_batch_confusion,
    compute_per_sample_metrics,
    metrics_from_confusion,
)
from models.attention_unet import AttentionUNet
from preprocessing.dataset import MMOTUDataset
from preprocessing.transforms import denormalize_tensor
from preprocessing.visualize_samples import overlay_mask_on_image
from utils.device import inspect_device
from utils.io_utils import ensure_dir, get_project_root, load_config, save_json
from utils.logging_utils import setup_logger
from utils.reproducibility import set_seed


def plot_training_curves(history_df: pd.DataFrame, output_path: Path) -> None:
    """Plot training/validation loss, Dice, IoU, and learning rate curves."""
    epochs = history_df["epoch"].to_numpy()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # Loss curves
    ax = axes[0, 0]
    ax.plot(epochs, history_df["train_loss"], label="Train Loss (Dice+BCE)", marker="o", markersize=3)
    ax.plot(epochs, history_df["val_loss"], label="Val Loss (Dice+BCE)", marker="s", markersize=3)
    ax.set_title("Combined Dice + BCE Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.3)
    ax.legend()

    # Dice curves
    ax = axes[0, 1]
    ax.plot(epochs, history_df["train_dice"], label="Train Dice", marker="o", markersize=3)
    ax.plot(epochs, history_df["val_dice"], label="Val Dice", marker="s", markersize=3)
    best_idx = int(history_df["val_dice"].idxmax())
    best_ep = int(history_df.loc[best_idx, "epoch"])
    best_dice = float(history_df.loc[best_idx, "val_dice"])
    ax.axvline(best_ep, color="gray", linestyle="--", alpha=0.6, label=f"Best Epoch {best_ep} ({best_dice:.3f})")
    ax.set_title("Dice Coefficient")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Dice")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend()

    # IoU curves
    ax = axes[1, 0]
    ax.plot(epochs, history_df["train_iou"], label="Train IoU", marker="o", markersize=3)
    ax.plot(epochs, history_df["val_iou"], label="Val IoU", marker="s", markersize=3)
    ax.set_title("Intersection over Union (IoU)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("IoU")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend()

    # Validation Precision / Recall / Specificity
    ax = axes[1, 1]
    ax.plot(epochs, history_df["val_precision"], label="Val Precision", marker="o", markersize=3)
    ax.plot(epochs, history_df["val_recall"], label="Val Recall", marker="s", markersize=3)
    ax.plot(epochs, history_df["val_specificity"], label="Val Specificity", marker="^", markersize=3)
    ax.set_title("Validation Precision, Recall & Specificity")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend()

    fig.suptitle("Attention U-Net Segmentation Training & Validation Curves", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_test_predictions_grid(
    samples_info: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Plot Original Image | Ground-Truth Mask | Predicted Mask | Overlay for selected test cases."""
    fig, axes = plt.subplots(len(samples_info), 4, figsize=(15, 3.4 * len(samples_info)), squeeze=False)
    headers = ["Original Ultrasound", "Ground-Truth Mask", "Predicted Mask", "Prediction Overlay"]

    for r, item in enumerate(samples_info):
        img = item["image"]
        gt = item["gt_mask"] * 255
        pred = item["pred_mask"] * 255
        # Green contour/fill for GT? Keep overlay clean: red for prediction + yellow/cyan GT outline
        overlay = overlay_mask_on_image(img, item["pred_mask"])

        panels = [img, gt, pred, overlay]
        cmaps = [None, "gray", "gray", None]

        for c, (panel, cmap) in enumerate(zip(panels, cmaps)):
            ax = axes[r, c]
            ax.imshow(panel, cmap=cmap)
            if r == 0:
                ax.set_title(headers[c], fontsize=10.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel(
                    f"{item['sample_id']}.JPG\n{item['class_name'].replace('_', ' ')}\nDice={item['dice']:.3f}\nIoU={item['iou']:.3f}",
                    fontsize=8.5,
                    rotation=0,
                    labelpad=60,
                    va="center",
                )
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Attention U-Net Test Set Predictions (MMOTU OTU_2d)", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained Attention U-Net on test set.")
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to trained checkpoint (defaults to checkpoints/attention_unet_best.pt).",
    )
    args = parser.parse_args()

    project_root = get_project_root()
    cfg = load_config(args.config)
    seg_cfg = cfg["segmentation"]

    set_seed(int(cfg["project"]["seed"]), deterministic=bool(cfg["project"].get("deterministic", True)))
    device_info = inspect_device(
        preferred=str(cfg["device"].get("preferred", "auto")),
        cpu_threads=cfg["device"].get("cpu_threads"),
    )
    device = device_info.device
    logger = setup_logger(
        "evaluate_segmentation",
        log_dir=project_root / cfg["paths"]["logs"],
        log_file="segmentation_training.log",
    )

    ckpt_path = args.checkpoint or (project_root / cfg["paths"]["checkpoints"] / "attention_unet_best.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Trained checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ckpt_seg = ckpt.get("config", {}).get("segmentation", seg_cfg)
    features = tuple(int(x) for x in ckpt_seg.get("features", seg_cfg.get("features", [16, 32, 64, 128, 256])))
    threshold = float(ckpt_seg.get("threshold", seg_cfg.get("threshold", 0.5)))

    model = AttentionUNet(
        in_channels=int(ckpt_seg.get("in_channels", 3)),
        out_channels=int(ckpt_seg.get("out_channels", 1)),
        features=features,
        dropout=float(ckpt_seg.get("dropout", 0.1)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    logger.info(
        "Loaded best checkpoint %s (epoch=%d, best_val_dice=%.4f)",
        ckpt_path,
        int(ckpt["epoch"]),
        float(ckpt["best_val_dice"]),
    )

    data_cfg = cfg["data"]
    test_csv = project_root / data_cfg["splits_dir"] / "otu2d_test.csv"
    test_ds = MMOTUDataset(
        split_source=test_csv,
        data_cfg=data_cfg,
        split="test",
        task="segmentation",
        project_root=project_root,
        return_metadata=True,
        verify_files=True,
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=int(seg_cfg.get("batch_size", 16)),
        shuffle=False,
        num_workers=0,
    )

    pred_masks_dir = ensure_dir(project_root / cfg["paths"]["results_predictions"] / "segmentation_masks")
    mean = tuple(float(x) for x in data_cfg["preprocessing"]["normalize_mean"])
    std = tuple(float(x) for x in data_cfg["preprocessing"]["normalize_std"])

    tp_list: list[np.ndarray] = []
    fp_list: list[np.ndarray] = []
    fn_list: list[np.ndarray] = []
    tn_list: list[np.ndarray] = []
    per_sample_rows: list[dict[str, Any]] = []
    visual_pool: list[dict[str, Any]] = []

    with torch.no_grad():
        for batch in test_loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            logits = model(images)
            probs = torch.sigmoid(logits).squeeze(1)

            conf = compute_batch_confusion(probs, masks, threshold=threshold, from_logits=False)
            tp_list.append(conf["tp"])
            fp_list.append(conf["fp"])
            fn_list.append(conf["fn"])
            tn_list.append(conf["tn"])

            per_metrics = compute_per_sample_metrics(conf["tp"], conf["fp"], conf["fn"], conf["tn"])
            preds_np = (probs.cpu().numpy() >= threshold).astype(np.uint8)
            masks_np = masks.cpu().numpy().astype(np.uint8)

            for i in range(len(preds_np)):
                sid = str(batch["sample_id"][i])
                cname = str(batch["class_name"][i])
                mask_save_path = pred_masks_dir / f"{sid}_pred.png"
                Image.fromarray(preds_np[i] * 255, mode="L").save(mask_save_path)

                row = {
                    "sample_id": sid,
                    "class_name": cname,
                    "dice": round(float(per_metrics["dice"][i]), 6),
                    "iou": round(float(per_metrics["iou"][i]), 6),
                    "precision": round(float(per_metrics["precision"][i]), 6),
                    "recall": round(float(per_metrics["recall"][i]), 6),
                    "specificity": round(float(per_metrics["specificity"][i]), 6),
                    "pred_fg_ratio": round(float(preds_np[i].mean()), 6),
                    "gt_fg_ratio": round(float(masks_np[i].mean()), 6),
                    "pred_mask_path": str(mask_save_path.relative_to(project_root)).replace("\\", "/"),
                }
                per_sample_rows.append(row)
                visual_pool.append(
                    {
                        "sample_id": sid,
                        "class_name": cname,
                        "dice": float(per_metrics["dice"][i]),
                        "iou": float(per_metrics["iou"][i]),
                        "image": denormalize_tensor(batch["image"][i], mean=mean, std=std),
                        "gt_mask": masks_np[i],
                        "pred_mask": preds_np[i],
                    }
                )

    summary = metrics_from_confusion(
        tp=np.concatenate(tp_list),
        fp=np.concatenate(fp_list),
        fn=np.concatenate(fn_list),
        tn=np.concatenate(tn_list),
    )
    summary["test_samples"] = len(test_ds)
    summary["best_epoch"] = int(ckpt["epoch"])
    summary["best_val_dice"] = float(ckpt["best_val_dice"])
    summary["threshold"] = threshold

    tables_dir = ensure_dir(project_root / cfg["paths"]["results_tables"])
    pred_dir = ensure_dir(project_root / cfg["paths"]["results_predictions"])
    figs_dir = ensure_dir(project_root / cfg["paths"]["results_figures"])

    save_json(summary, tables_dir / "segmentation_test_metrics.json")
    pd.DataFrame([summary]).to_csv(tables_dir / "segmentation_test_metrics.csv", index=False)

    per_sample_df = pd.DataFrame(per_sample_rows)
    per_sample_df.to_csv(pred_dir / "segmentation_test_predictions.csv", index=False)

    # Per-class test breakdown
    per_class_df = (
        per_sample_df.groupby("class_name")[["dice", "iou", "precision", "recall", "specificity"]]
        .agg(["count", "mean", "std"])
        .round(4)
    )
    per_class_df.to_csv(tables_dir / "segmentation_test_per_class.csv")

    # Training curve plot
    history_csv = tables_dir / "segmentation_history.csv"
    if history_csv.exists():
        hist_df = pd.read_csv(history_csv)
        plot_training_curves(hist_df, figs_dir / "segmentation_training_curves.png")

    # Select 6 diverse test samples across performance quantiles (2 high, 2 median, 2 lower)
    visual_pool.sort(key=lambda item: item["dice"], reverse=True)
    n_vis = len(visual_pool)
    indices = sorted(
        {
            0,
            min(2, n_vis - 1),
            n_vis // 2,
            min(n_vis // 2 + 1, n_vis - 1),
            max(0, n_vis - 2),
            n_vis - 1,
        }
    )
    chosen_vis = [visual_pool[idx] for idx in indices]
    plot_test_predictions_grid(chosen_vis, figs_dir / "segmentation_test_predictions.png")

    logger.info(
        "Test Evaluation (n=%d) | Dice=%.4f (+/- %.4f) | IoU=%.4f | Precision=%.4f | Recall=%.4f | Specificity=%.4f",
        len(test_ds),
        summary["dice"],
        summary["dice_std"],
        summary["iou"],
        summary["precision"],
        summary["recall"],
        summary["specificity"],
    )


if __name__ == "__main__":
    main()

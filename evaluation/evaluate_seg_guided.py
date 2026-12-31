"""Evaluate proposed Seg-Guided Hybrid CNN-ViT and run 4-way comparison.

Strictly evaluates on the untouched test split (n=221) using Attention U-Net
predicted segmentation masks only (never ground-truth masks as model inputs).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from sklearn.preprocessing import label_binarize
import torch

from evaluation.classification_metrics import compute_classification_metrics
from evaluation.evaluate_classification import (
    plot_confusion_matrix,
    plot_roc_curves,
    plot_training_curves,
)
from models.seg_guided_hybrid import build_seg_guided_hybrid_model
from preprocessing.seg_guided_dataset import SegGuidedMMOTUDataset
from preprocessing.transforms import denormalize_tensor
from utils.device import inspect_device
from utils.io_utils import ensure_dir, get_project_root, load_config, load_json, save_json
from utils.logging_utils import setup_logger
from utils.reproducibility import set_seed


def plot_four_way_metrics(comp_df: pd.DataFrame, output_path: Path) -> None:
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "roc_auc_macro"]
    labels = ["Accuracy", "Macro\nPrecision", "Macro\nRecall", "Macro\nF1", "Weighted\nF1", "Macro\nROC-AUC"]
    colors = ["#4c72b0", "#dd8452", "#55a868", "#8172b3"]

    x = np.arange(len(metrics))
    width = 0.20
    fig, ax = plt.subplots(figsize=(13.5, 5.8))

    for idx, (_, row) in enumerate(comp_df.iterrows()):
        vals = [float(row[m]) for m in metrics]
        offset = (idx - (len(comp_df) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width, label=str(row["display_name"]), color=colors[idx % len(colors)])
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.012,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0.0, 1.09)
    ax.set_ylabel("Test Score (n=221)", fontsize=10.5)
    ax.set_title("Four-Way Model Comparison on MMOTU OTU_2d Held-Out Test Set", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_four_way_macro_roc(
    pred_files: dict[str, Path],
    class_names: list[str],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 7.0))
    colors = {
        "EfficientNet-B0": "#4c72b0",
        "ViT-S/16": "#dd8452",
        "Hybrid CNN-ViT": "#55a868",
        "Seg-Guided Hybrid": "#8172b3",
    }
    fpr_grid = np.linspace(0.0, 1.0, 201)
    prob_cols = [f"prob_{c}" for c in class_names]

    for label, csv_path in pred_files.items():
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        y_true = df["true_class_id"].to_numpy(dtype=np.int64)
        y_prob = df[prob_cols].to_numpy(dtype=np.float64)
        y_bin = label_binarize(y_true, classes=list(range(len(class_names))))

        tprs, aucs = [], []
        for cid in range(len(class_names)):
            fpr, tpr, _ = roc_curve(y_bin[:, cid], y_prob[:, cid])
            interp_tpr = np.interp(fpr_grid, fpr, tpr)
            interp_tpr[0] = 0.0
            tprs.append(interp_tpr)
            aucs.append(float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr)))

        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        ax.plot(
            fpr_grid,
            mean_tpr,
            lw=2.1,
            color=colors.get(label, "black"),
            label=f"{label} (Macro AUC = {float(np.mean(aucs)):.4f})",
        )

    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Random Chance (AUC = 0.5000)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate", fontsize=10.5)
    ax.set_ylabel("True Positive Rate (Macro Avg)", fontsize=10.5)
    ax.set_title("Test Set Macro-Average OvR ROC Comparison (4 Models)", fontsize=12.5, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_four_way_confusion_matrices(
    metrics_map: dict[str, dict[str, Any]],
    class_names: list[str],
    output_path: Path,
) -> None:
    short_names = [c.replace("_", " ") for c in class_names]
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 13.0))

    for idx, (label, metrics) in enumerate(metrics_map.items()):
        r, c = divmod(idx, 2)
        ax = axes[r, c]
        cm = np.asarray(metrics["confusion_matrix"])
        cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks(np.arange(len(short_names)))
        ax.set_yticks(np.arange(len(short_names)))
        ax.set_xticklabels(short_names, rotation=35, ha="right", fontsize=8)
        ax.set_yticklabels(short_names, fontsize=8)
        ax.set_xlabel("Predicted Class", fontsize=9)
        ax.set_ylabel("True Class", fontsize=9)
        ax.set_title(
            f"{label}\nAcc={metrics['accuracy']:.3f} | Macro-F1={metrics['f1_macro']:.3f} | AUC={metrics['roc_auc_macro']:.3f}",
            fontsize=10.5,
            fontweight="bold",
        )
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if cm_norm[i, j] > 0.55 else "black"
                ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color=color, fontsize=8)

    fig.suptitle("Held-Out Test Confusion Matrices — All 4 Models (n=221)", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_four_way_training_curves(history_files: dict[str, Path], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    colors = {
        "EfficientNet-B0": "#4c72b0",
        "ViT-S/16": "#dd8452",
        "Hybrid CNN-ViT": "#55a868",
        "Seg-Guided Hybrid": "#8172b3",
    }

    for label, csv_path in history_files.items():
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        ep = df["epoch"].to_numpy()
        col = colors.get(label, "black")
        axes[0].plot(ep, df["val_loss"], label=label, color=col, marker="o", markersize=3)
        axes[1].plot(ep, df["val_acc"], label=label, color=col, marker="o", markersize=3)
        axes[2].plot(ep, df["val_f1_macro"], label=label, color=col, marker="o", markersize=3)

    axes[0].set_title("Validation Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8.5)

    axes[2].set_title("Validation Macro-F1")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro-F1")
    axes[2].set_ylim(0.0, 1.0)
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=8.5)

    fig.suptitle("Validation Learning Curves Across All 4 Models", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_seg_guided_sample_grid(samples: list[dict[str, Any]], output_path: Path) -> None:
    """Display Original, Predicted Mask, Tumor-Focused View, and Classification Outcome."""
    fig, axes = plt.subplots(len(samples), 3, figsize=(12.2, 3.3 * len(samples)), squeeze=False)
    headers = ["Original Ultrasound", "Attention U-Net Pred Mask", "Tumor-Focused View"]

    for r, item in enumerate(samples):
        ok = item["true_id"] == item["pred_id"]
        color = "#1b7837" if ok else "#b2182b"
        tag = "CORRECT" if ok else "ERROR"
        panels = [item["orig_img"], item["pred_mask"], item["tumor_img"]]
        cmaps = [None, "magma", None]
        for c, (panel, cmap) in enumerate(zip(panels, cmaps)):
            ax = axes[r, c]
            ax.imshow(panel, cmap=cmap, vmin=0.0 if cmap == "magma" else None, vmax=1.0 if cmap == "magma" else None)
            if r == 0:
                ax.set_title(headers[c], fontsize=10, fontweight="bold")
            if c == 0:
                ax.set_ylabel(
                    f"{item['sample_id']}.JPG [{tag}]\nTrue: {item['true_name'].replace('_', ' ')}\nPred: {item['pred_name'].replace('_', ' ')}\n({item['conf']*100:.1f}%) | Dice={item['seg_dice']:.2f}",
                    fontsize=8.0,
                    color=color,
                    rotation=0,
                    labelpad=72,
                    va="center",
                )
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Seg-Guided Hybrid CNN-ViT — Test Predictions & Predicted Masks", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate proposed Seg-Guided Hybrid CNN-ViT.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    project_root = get_project_root()
    cfg = load_config(args.config)
    set_seed(int(cfg["project"]["seed"]), deterministic=bool(cfg["project"].get("deterministic", True)))
    device_info = inspect_device(
        preferred=str(cfg["device"].get("preferred", "auto")),
        cpu_threads=cfg["device"].get("cpu_threads"),
    )
    device = device_info.device
    logger = setup_logger(
        "eval_seg_guided_hybrid",
        log_dir=project_root / cfg["paths"]["logs"],
        log_file="seg_guided_hybrid_training.log",
    )

    ckpt_path = args.checkpoint or (project_root / cfg["paths"]["checkpoints"] / "seg_guided_hybrid_best.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ckpt_cfg = ckpt.get("config", cfg)
    data_cfg = ckpt_cfg["data"]
    sg_cfg = ckpt_cfg["seg_guided_hybrid"]
    class_names = list(data_cfg["class_names"])

    model = build_seg_guided_hybrid_model(ckpt_cfg, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    logger.info(
        "Loaded SegGuidedHybridCNNViT %s (epoch=%d, best_val_f1=%.4f, best_val_acc=%.4f)",
        ckpt_path,
        int(ckpt["epoch"]),
        float(ckpt["best_val_f1"]),
        float(ckpt["best_val_acc"]),
    )

    test_csv = project_root / data_cfg["splits_dir"] / "otu2d_test_with_pred_masks.csv"
    test_ds = SegGuidedMMOTUDataset(
        split_source=test_csv,
        data_cfg=data_cfg,
        tumor_focus_cfg=sg_cfg.get("tumor_focus", {}),
        split="test",
        project_root=project_root,
        return_metadata=True,
        verify_files=True,
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=int(sg_cfg["training"].get("batch_size", 16)),
        shuffle=False,
        num_workers=0,
    )

    # Load Attention U-Net per-sample test Dice strictly for post-hoc error analysis
    seg_pred_csv = project_root / cfg["paths"]["results_predictions"] / "segmentation_test_predictions.csv"
    seg_dice_map: dict[str, float] = {}
    if seg_pred_csv.exists():
        seg_df = pd.read_csv(seg_pred_csv)
        seg_dice_map = {str(r["sample_id"]): float(r["dice"]) for _, r in seg_df.iterrows()}

    mean = tuple(float(x) for x in data_cfg["preprocessing"]["normalize_mean"])
    std = tuple(float(x) for x in data_cfg["preprocessing"]["normalize_std"])

    all_probs, all_targets, stream_ws = [], [], []
    pred_rows = []
    correct_vis, wrong_vis = [], []

    with torch.no_grad():
        for batch in test_loader:
            orig = batch["orig_image"].to(device)
            tumor = batch["tumor_image"].to(device)
            labels = batch["label"].numpy()
            logits, aux = model(orig, tumor, return_aux=True)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            sw = aux["stream_weights"].cpu().numpy()

            all_probs.append(probs)
            all_targets.append(labels)
            stream_ws.append(sw)

            for i in range(len(labels)):
                sid = str(batch["sample_id"][i])
                true_id = int(labels[i])
                pred_id = int(np.argmax(probs[i]))
                conf = float(probs[i, pred_id])
                seg_dice = seg_dice_map.get(sid, float("nan"))

                row: dict[str, Any] = {
                    "sample_id": sid,
                    "true_class_id": true_id,
                    "true_class_name": class_names[true_id],
                    "pred_class_id": pred_id,
                    "pred_class_name": class_names[pred_id],
                    "confidence": round(conf, 6),
                    "correct": bool(true_id == pred_id),
                    "w_cnn_orig": round(float(sw[i, 0]), 6),
                    "w_cnn_tumor": round(float(sw[i, 1]), 6),
                    "w_vit_orig": round(float(sw[i, 2]), 6),
                    "used_roi_crop": bool(batch["used_roi_crop"][i]),
                    "pred_fg_ratio": round(float(batch["pred_fg_ratio"][i]), 6),
                    "seg_dice_audit": round(seg_dice, 6) if not np.isnan(seg_dice) else None,
                }
                for cid, cname in enumerate(class_names):
                    row[f"prob_{cname}"] = round(float(probs[i, cid]), 6)
                pred_rows.append(row)

                vis_item = {
                    "sample_id": sid,
                    "true_id": true_id,
                    "pred_id": pred_id,
                    "true_name": class_names[true_id],
                    "pred_name": class_names[pred_id],
                    "conf": conf,
                    "seg_dice": seg_dice if not np.isnan(seg_dice) else 0.0,
                    "orig_img": denormalize_tensor(batch["orig_image"][i], mean=mean, std=std),
                    "tumor_img": denormalize_tensor(batch["tumor_image"][i], mean=mean, std=std),
                    "pred_mask": batch["pred_mask"][i].numpy(),
                }
                if true_id == pred_id:
                    correct_vis.append(vis_item)
                else:
                    wrong_vis.append(vis_item)

    # Single-sample inference verification
    s0 = test_ds[0]
    with torch.no_grad():
        single_p = torch.softmax(
            model(s0["orig_image"].unsqueeze(0).to(device), s0["tumor_image"].unsqueeze(0).to(device)),
            dim=1,
        ).cpu().numpy()[0]
    assert np.allclose(single_p, all_probs[0][0], atol=1e-4)

    y_prob = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    sw_mean = np.concatenate(stream_ws, axis=0).mean(axis=0)
    metrics = compute_classification_metrics(y_true=y_true, y_prob=y_prob, class_names=class_names)

    pred_df = pd.DataFrame(pred_rows)
    # Post-hoc audit: does low segmentation Dice correlate with classification error?
    seg_error_audit: dict[str, Any] = {}
    if pred_df["seg_dice_audit"].notna().any():
        low_seg = pred_df[pred_df["seg_dice_audit"] < 0.70]
        high_seg = pred_df[pred_df["seg_dice_audit"] >= 0.70]
        seg_error_audit = {
            "mean_seg_dice_correct": round(float(pred_df[pred_df["correct"]]["seg_dice_audit"].mean()), 4),
            "mean_seg_dice_wrong": round(float(pred_df[~pred_df["correct"]]["seg_dice_audit"].mean()), 4),
            "acc_when_seg_dice_ge_070": round(float(high_seg["correct"].mean()), 4) if len(high_seg) else None,
            "count_seg_dice_ge_070": int(len(high_seg)),
            "acc_when_seg_dice_lt_070": round(float(low_seg["correct"].mean()), 4) if len(low_seg) else None,
            "count_seg_dice_lt_070": int(len(low_seg)),
        }

    tables_dir = ensure_dir(project_root / cfg["paths"]["results_tables"])
    pred_dir = ensure_dir(project_root / cfg["paths"]["results_predictions"])
    figs_dir = ensure_dir(project_root / cfg["paths"]["results_figures"])

    summary = {
        "model_key": "seg_guided_hybrid",
        "backbone_name": f"shared {model.cnn_backbone_name} (orig+tumor) + {model.vit_backbone_name}",
        "best_epoch": int(ckpt["epoch"]),
        "best_val_f1_macro": float(ckpt["best_val_f1"]),
        "best_val_accuracy": float(ckpt["best_val_acc"]),
        "test_samples": int(len(test_ds)),
        "accuracy": metrics["accuracy"],
        "precision_macro": metrics["precision_macro"],
        "recall_macro": metrics["recall_macro"],
        "f1_macro": metrics["f1_macro"],
        "precision_weighted": metrics["precision_weighted"],
        "recall_weighted": metrics["recall_weighted"],
        "f1_weighted": metrics["f1_weighted"],
        "roc_auc_macro": metrics["roc_auc_macro"],
        "roc_auc_weighted": metrics["roc_auc_weighted"],
        "mean_stream_weights": {
            "cnn_orig": float(sw_mean[0]),
            "cnn_tumor": float(sw_mean[1]),
            "vit_orig": float(sw_mean[2]),
        },
        "segmentation_quality_impact_audit": seg_error_audit,
        "per_class_roc_auc": metrics["per_class_roc_auc"],
        "confusion_matrix": metrics["confusion_matrix"],
    }
    save_json(summary, tables_dir / "seg_guided_hybrid_test_metrics.json")
    pd.DataFrame(
        [{k: v for k, v in summary.items() if not isinstance(v, (dict, list))}]
    ).to_csv(tables_dir / "seg_guided_hybrid_test_metrics.csv", index=False)
    (tables_dir / "seg_guided_hybrid_classification_report.txt").write_text(
        metrics["classification_report_text"], encoding="utf-8"
    )
    save_json(metrics["classification_report_dict"], tables_dir / "seg_guided_hybrid_classification_report.json")
    pred_df.to_csv(pred_dir / "seg_guided_hybrid_test_predictions.csv", index=False)

    # Individual plots
    title_label = "Seg-Guided Hybrid CNN-ViT (Proposed)"
    hist_csv = tables_dir / "seg_guided_hybrid_history.csv"
    if hist_csv.exists():
        plot_training_curves(pd.read_csv(hist_csv), title_label, figs_dir / "seg_guided_hybrid_training_curves.png")
    plot_confusion_matrix(
        np.asarray(metrics["confusion_matrix"]),
        class_names,
        title_label,
        figs_dir / "seg_guided_hybrid_confusion_matrix.png",
    )
    plot_roc_curves(
        metrics["roc_curves"],
        class_names,
        metrics["roc_auc_macro"],
        title_label,
        figs_dir / "seg_guided_hybrid_roc_curves.png",
    )

    correct_vis.sort(key=lambda x: x["conf"], reverse=True)
    wrong_vis.sort(key=lambda x: x["seg_dice"])
    selected_vis = correct_vis[:3] + wrong_vis[:3]
    plot_seg_guided_sample_grid(selected_vis, figs_dir / "seg_guided_hybrid_sample_predictions.png")

    # 4-Way Comparison Table & Plots
    eff_m = load_json(tables_dir / "efficientnet_b0_test_metrics.json")
    vit_m = load_json(tables_dir / "vit_small_test_metrics.json")
    hyb_m = load_json(tables_dir / "hybrid_cnn_vit_test_metrics.json")

    eff_rep = load_json(tables_dir / "efficientnet_b0_classification_report.json")
    vit_rep = load_json(tables_dir / "vit_small_classification_report.json")
    hyb_rep = load_json(tables_dir / "hybrid_cnn_vit_classification_report.json")
    sg_rep = metrics["classification_report_dict"]

    comp_rows = []
    for disp, m in [
        ("EfficientNet-B0", eff_m),
        ("ViT-S/16", vit_m),
        ("Hybrid CNN-ViT", hyb_m),
        ("Seg-Guided Hybrid", summary),
    ]:
        comp_rows.append(
            {
                "display_name": disp,
                "backbone": m["backbone_name"],
                "best_epoch": m["best_epoch"],
                "best_val_f1_macro": round(float(m["best_val_f1_macro"]), 4),
                "best_val_accuracy": round(float(m["best_val_accuracy"]), 4),
                "accuracy": round(float(m["accuracy"]), 4),
                "precision_macro": round(float(m["precision_macro"]), 4),
                "recall_macro": round(float(m["recall_macro"]), 4),
                "f1_macro": round(float(m["f1_macro"]), 4),
                "f1_weighted": round(float(m["f1_weighted"]), 4),
                "roc_auc_macro": round(float(m["roc_auc_macro"]), 4),
                "roc_auc_weighted": round(float(m["roc_auc_weighted"]), 4),
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(tables_dir / "four_way_model_comparison.csv", index=False)
    save_json(comp_rows, tables_dir / "four_way_model_comparison.json")

    per_cls_rows = []
    for cname in class_names:
        per_cls_rows.append(
            {
                "class_name": cname,
                "support": int(sg_rep[cname]["support"]),
                "eff_f1": round(float(eff_rep[cname]["f1-score"]), 4),
                "vit_f1": round(float(vit_rep[cname]["f1-score"]), 4),
                "hybrid_f1": round(float(hyb_rep[cname]["f1-score"]), 4),
                "seg_guided_f1": round(float(sg_rep[cname]["f1-score"]), 4),
                "eff_auc": round(float(eff_m["per_class_roc_auc"][cname]), 4),
                "vit_auc": round(float(vit_m["per_class_roc_auc"][cname]), 4),
                "hybrid_auc": round(float(hyb_m["per_class_roc_auc"][cname]), 4),
                "seg_guided_auc": round(float(summary["per_class_roc_auc"][cname]), 4),
            }
        )
    pd.DataFrame(per_cls_rows).to_csv(tables_dir / "four_way_per_class_comparison.csv", index=False)

    plot_four_way_metrics(comp_df, figs_dir / "four_way_comparison_metrics.png")
    plot_four_way_macro_roc(
        {
            "EfficientNet-B0": pred_dir / "efficientnet_b0_test_predictions.csv",
            "ViT-S/16": pred_dir / "vit_small_test_predictions.csv",
            "Hybrid CNN-ViT": pred_dir / "hybrid_cnn_vit_test_predictions.csv",
            "Seg-Guided Hybrid": pred_dir / "seg_guided_hybrid_test_predictions.csv",
        },
        class_names,
        figs_dir / "four_way_comparison_roc.png",
    )
    plot_four_way_confusion_matrices(
        {
            "EfficientNet-B0": eff_m,
            "ViT-S/16": vit_m,
            "Hybrid CNN-ViT": hyb_m,
            "Seg-Guided Hybrid": summary,
        },
        class_names,
        figs_dir / "four_way_confusion_matrices.png",
    )
    plot_four_way_training_curves(
        {
            "EfficientNet-B0": tables_dir / "efficientnet_b0_history.csv",
            "ViT-S/16": tables_dir / "vit_small_history.csv",
            "Hybrid CNN-ViT": tables_dir / "hybrid_cnn_vit_history.csv",
            "Seg-Guided Hybrid": tables_dir / "seg_guided_hybrid_history.csv",
        },
        figs_dir / "four_way_training_curves.png",
    )

    logger.info(
        "Test Evaluation [SegGuidedHybrid] (n=%d) | Acc=%.4f | Macro-P=%.4f | Macro-R=%.4f | Macro-F1=%.4f | Macro-AUC=%.4f | gates=(%.2f/%.2f/%.2f)",
        len(test_ds),
        metrics["accuracy"],
        metrics["precision_macro"],
        metrics["recall_macro"],
        metrics["f1_macro"],
        metrics["roc_auc_macro"],
        float(sw_mean[0]),
        float(sw_mean[1]),
        float(sw_mean[2]),
    )
    if seg_error_audit:
        logger.info("Segmentation quality impact audit: %s", seg_error_audit)


if __name__ == "__main__":
    main()

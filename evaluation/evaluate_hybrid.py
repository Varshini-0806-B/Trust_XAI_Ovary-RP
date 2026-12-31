"""Evaluate Hybrid CNN-ViT on held-out test set and compare against EfficientNet-B0 and ViT-S/16."""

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
    plot_sample_predictions,
    plot_training_curves,
)
from models.hybrid_cnn_vit import build_hybrid_model
from preprocessing.dataset import MMOTUDataset
from preprocessing.transforms import denormalize_tensor
from utils.device import inspect_device
from utils.io_utils import ensure_dir, get_project_root, load_config, load_json, save_json
from utils.logging_utils import setup_logger
from utils.reproducibility import set_seed


def plot_three_way_metrics(comp_df: pd.DataFrame, output_path: Path) -> None:
    """Bar chart comparing Accuracy, Macro Precision/Recall/F1, Weighted F1, and Macro AUC."""
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "roc_auc_macro"]
    labels = ["Accuracy", "Macro\nPrecision", "Macro\nRecall", "Macro\nF1", "Weighted\nF1", "Macro\nROC-AUC"]
    colors = ["#4c72b0", "#dd8452", "#55a868"]

    x = np.arange(len(metrics))
    width = 0.25
    fig, ax = plt.subplots(figsize=(12.5, 5.5))

    for idx, (_, row) in enumerate(comp_df.iterrows()):
        vals = [float(row[m]) for m in metrics]
        bars = ax.bar(x + (idx - 1) * width, vals, width=width, label=str(row["display_name"]), color=colors[idx])
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.012,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Test Score (n=221)", fontsize=10.5)
    ax.set_title("Model Comparison on MMOTU OTU_2d Held-Out Test Set", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_three_way_macro_roc(
    pred_files: dict[str, Path],
    class_names: list[str],
    output_path: Path,
) -> None:
    """Plot macro-average OvR ROC curves for EfficientNet-B0, ViT-S/16, and Hybrid CNN-ViT."""
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    colors = {
        "EfficientNet-B0": "#4c72b0",
        "ViT-S/16": "#dd8452",
        "Hybrid CNN-ViT": "#55a868",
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

        tprs = []
        aucs = []
        for cid in range(len(class_names)):
            fpr, tpr, _ = roc_curve(y_bin[:, cid], y_prob[:, cid])
            interp_tpr = np.interp(fpr_grid, fpr, tpr)
            interp_tpr[0] = 0.0
            tprs.append(interp_tpr)
            aucs.append(float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr)))

        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        macro_auc = float(np.mean(aucs))
        ax.plot(
            fpr_grid,
            mean_tpr,
            lw=2.2,
            color=colors.get(label, "black"),
            label=f"{label} (Macro AUC = {macro_auc:.4f})",
        )

    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Random Chance (AUC = 0.5000)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate", fontsize=10.5)
    ax.set_ylabel("True Positive Rate (Macro Avg)", fontsize=10.5)
    ax.set_title("Test Set Macro-Average OvR ROC Comparison", fontsize=12.5, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_three_way_confusion_matrices(
    metrics_map: dict[str, dict[str, Any]],
    class_names: list[str],
    output_path: Path,
) -> None:
    """Plot EfficientNet-B0, ViT-S/16, and Hybrid CNN-ViT normalized confusion matrices side-by-side."""
    short_names = [c.replace("_", " ") for c in class_names]
    fig, axes = plt.subplots(1, len(metrics_map), figsize=(7.2 * len(metrics_map), 6.5), squeeze=False)

    for idx, (label, metrics) in enumerate(metrics_map.items()):
        ax = axes[0, idx]
        cm = np.asarray(metrics["confusion_matrix"])
        cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks(np.arange(len(short_names)))
        ax.set_yticks(np.arange(len(short_names)))
        ax.set_xticklabels(short_names, rotation=40, ha="right", fontsize=7.5)
        if idx == 0:
            ax.set_yticklabels(short_names, fontsize=8)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Predicted Class", fontsize=9)
        if idx == 0:
            ax.set_ylabel("True Class", fontsize=9)
        ax.set_title(f"{label}\nAcc={metrics['accuracy']:.3f} | F1={metrics['f1_macro']:.3f}", fontsize=10.5, fontweight="bold")

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if cm_norm[i, j] > 0.55 else "black"
                ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color=color, fontsize=7.5)

    fig.suptitle("Held-Out Test Confusion Matrices (n=221)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_three_way_training_curves(
    history_files: dict[str, Path],
    output_path: Path,
) -> None:
    """Compare validation loss, accuracy, and Macro-F1 training trajectories."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    colors = {
        "EfficientNet-B0": "#4c72b0",
        "ViT-S/16": "#dd8452",
        "Hybrid CNN-ViT": "#55a868",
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

    fig.suptitle("Validation Learning Curves Across Architectures", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Hybrid CNN-ViT and compare against baselines.")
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
        "eval_hybrid_cnn_vit",
        log_dir=project_root / cfg["paths"]["logs"],
        log_file="hybrid_cnn_vit_training.log",
    )

    ckpt_path = args.checkpoint or (project_root / cfg["paths"]["checkpoints"] / "hybrid_cnn_vit_best.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Hybrid checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ckpt_cfg = ckpt.get("config", cfg)
    data_cfg = ckpt_cfg["data"]
    class_names = list(data_cfg["class_names"])

    model = build_hybrid_model(ckpt_cfg, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    logger.info(
        "Loaded HybridCNNViT checkpoint %s (epoch=%d, best_val_f1=%.4f, best_val_acc=%.4f)",
        ckpt_path,
        int(ckpt["epoch"]),
        float(ckpt["best_val_f1"]),
        float(ckpt["best_val_acc"]),
    )

    test_csv = project_root / data_cfg["splits_dir"] / "otu2d_test.csv"
    test_ds = MMOTUDataset(
        split_source=test_csv,
        data_cfg=data_cfg,
        split="test",
        task="classification",
        project_root=project_root,
        return_metadata=True,
        verify_files=True,
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=int(ckpt_cfg.get("training", {}).get("batch_size", 16)),
        shuffle=False,
        num_workers=0,
    )

    mean = tuple(float(x) for x in data_cfg["preprocessing"]["normalize_mean"])
    std = tuple(float(x) for x in data_cfg["preprocessing"]["normalize_std"])

    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    gate_means: list[float] = []
    pred_rows: list[dict[str, Any]] = []
    correct_pool: list[dict[str, Any]] = []
    wrong_pool: list[dict[str, Any]] = []

    with torch.no_grad():
        for batch in test_loader:
            images = batch["image"].to(device)
            labels = batch["label"].numpy()
            logits, aux = model(images, return_aux=True)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            gates = aux["gate_weights"].mean(dim=1).cpu().numpy()

            all_probs.append(probs)
            all_targets.append(labels)
            gate_means.extend(gates.tolist())

            for i in range(len(labels)):
                true_id = int(labels[i])
                pred_id = int(np.argmax(probs[i]))
                conf = float(probs[i, pred_id])
                row: dict[str, Any] = {
                    "sample_id": str(batch["sample_id"][i]),
                    "true_class_id": true_id,
                    "true_class_name": class_names[true_id],
                    "pred_class_id": pred_id,
                    "pred_class_name": class_names[pred_id],
                    "confidence": round(conf, 6),
                    "cnn_gate_weight": round(float(gates[i]), 6),
                    "correct": bool(true_id == pred_id),
                }
                for cid, cname in enumerate(class_names):
                    row[f"prob_{cname}"] = round(float(probs[i, cid]), 6)
                pred_rows.append(row)

                vis_item = {
                    "sample_id": str(batch["sample_id"][i]),
                    "true_id": true_id,
                    "pred_id": pred_id,
                    "true_name": class_names[true_id],
                    "pred_name": class_names[pred_id],
                    "confidence": conf,
                    "image": denormalize_tensor(batch["image"][i], mean=mean, std=std),
                }
                if true_id == pred_id:
                    correct_pool.append(vis_item)
                else:
                    wrong_pool.append(vis_item)

    # Single-sample inference check
    single_x = test_ds[0]["image"].unsqueeze(0).to(device)
    with torch.no_grad():
        single_prob = torch.softmax(model(single_x), dim=1).cpu().numpy()[0]
    assert np.allclose(single_prob, all_probs[0][0], atol=1e-4)

    y_prob = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    metrics = compute_classification_metrics(y_true=y_true, y_prob=y_prob, class_names=class_names)

    tables_dir = ensure_dir(project_root / cfg["paths"]["results_tables"])
    pred_dir = ensure_dir(project_root / cfg["paths"]["results_predictions"])
    figs_dir = ensure_dir(project_root / cfg["paths"]["results_figures"])

    hybrid_summary = {
        "model_key": "hybrid_cnn_vit",
        "backbone_name": f"{model.cnn_backbone_name} + {model.vit_backbone_name}",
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
        "mean_test_cnn_gate": float(np.mean(gate_means)),
        "per_class_roc_auc": metrics["per_class_roc_auc"],
        "confusion_matrix": metrics["confusion_matrix"],
    }
    save_json(hybrid_summary, tables_dir / "hybrid_cnn_vit_test_metrics.json")
    pd.DataFrame(
        [{k: v for k, v in hybrid_summary.items() if not isinstance(v, (dict, list))}]
    ).to_csv(tables_dir / "hybrid_cnn_vit_test_metrics.csv", index=False)

    (tables_dir / "hybrid_cnn_vit_classification_report.txt").write_text(
        metrics["classification_report_text"], encoding="utf-8"
    )
    save_json(metrics["classification_report_dict"], tables_dir / "hybrid_cnn_vit_classification_report.json")
    pd.DataFrame(pred_rows).to_csv(pred_dir / "hybrid_cnn_vit_test_predictions.csv", index=False)

    # Individual Hybrid plots
    title_label = "Hybrid CNN-ViT (EfficientNet-B0 + ViT-S/16)"
    hist_csv = tables_dir / "hybrid_cnn_vit_history.csv"
    if hist_csv.exists():
        plot_training_curves(pd.read_csv(hist_csv), title_label, figs_dir / "hybrid_cnn_vit_training_curves.png")

    plot_confusion_matrix(
        np.asarray(metrics["confusion_matrix"]),
        class_names,
        title_label,
        figs_dir / "hybrid_cnn_vit_confusion_matrix.png",
    )
    plot_roc_curves(
        metrics["roc_curves"],
        class_names,
        metrics["roc_auc_macro"],
        title_label,
        figs_dir / "hybrid_cnn_vit_roc_curves.png",
    )

    correct_pool.sort(key=lambda x: x["confidence"], reverse=True)
    wrong_pool.sort(key=lambda x: x["confidence"], reverse=True)
    selected_correct = []
    seen_cls = set()
    for item in correct_pool:
        if item["true_id"] not in seen_cls:
            selected_correct.append(item)
            seen_cls.add(item["true_id"])
        if len(selected_correct) == 4:
            break
    selected_samples = selected_correct + wrong_pool[:4]
    if len(selected_samples) < 8:
        selected_samples.extend(correct_pool[: 8 - len(selected_samples)])
    plot_sample_predictions(selected_samples[:8], title_label, figs_dir / "hybrid_cnn_vit_sample_predictions.png")

    # 3-Way Comparison against EfficientNet-B0 and ViT-S/16
    eff_metrics = load_json(tables_dir / "efficientnet_b0_test_metrics.json")
    vit_metrics = load_json(tables_dir / "vit_small_test_metrics.json")
    eff_rep = load_json(tables_dir / "efficientnet_b0_classification_report.json")
    vit_rep = load_json(tables_dir / "vit_small_classification_report.json")
    hyb_rep = metrics["classification_report_dict"]

    comp_rows = []
    for disp, m in [
        ("EfficientNet-B0", eff_metrics),
        ("ViT-S/16", vit_metrics),
        ("Hybrid CNN-ViT", hybrid_summary),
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
    comp_df.to_csv(tables_dir / "model_comparison.csv", index=False)
    save_json(comp_rows, tables_dir / "model_comparison.json")

    per_cls_rows = []
    for cname in class_names:
        per_cls_rows.append(
            {
                "class_name": cname,
                "support": int(hyb_rep[cname]["support"]),
                "eff_f1": round(float(eff_rep[cname]["f1-score"]), 4),
                "vit_f1": round(float(vit_rep[cname]["f1-score"]), 4),
                "hybrid_f1": round(float(hyb_rep[cname]["f1-score"]), 4),
                "eff_auc": round(float(eff_metrics["per_class_roc_auc"][cname]), 4),
                "vit_auc": round(float(vit_metrics["per_class_roc_auc"][cname]), 4),
                "hybrid_auc": round(float(hybrid_summary["per_class_roc_auc"][cname]), 4),
            }
        )
    pd.DataFrame(per_cls_rows).to_csv(tables_dir / "per_class_f1_auc_comparison.csv", index=False)

    plot_three_way_metrics(comp_df, figs_dir / "model_comparison_metrics.png")
    plot_three_way_macro_roc(
        {
            "EfficientNet-B0": pred_dir / "efficientnet_b0_test_predictions.csv",
            "ViT-S/16": pred_dir / "vit_small_test_predictions.csv",
            "Hybrid CNN-ViT": pred_dir / "hybrid_cnn_vit_test_predictions.csv",
        },
        class_names,
        figs_dir / "model_comparison_roc.png",
    )
    plot_three_way_confusion_matrices(
        {
            "EfficientNet-B0": eff_metrics,
            "ViT-S/16": vit_metrics,
            "Hybrid CNN-ViT": hybrid_summary,
        },
        class_names,
        figs_dir / "model_comparison_confusion_matrices.png",
    )
    plot_three_way_training_curves(
        {
            "EfficientNet-B0": tables_dir / "efficientnet_b0_history.csv",
            "ViT-S/16": tables_dir / "vit_small_history.csv",
            "Hybrid CNN-ViT": tables_dir / "hybrid_cnn_vit_history.csv",
        },
        figs_dir / "model_comparison_training_curves.png",
    )

    logger.info(
        "Test Evaluation [HybridCNNViT] (n=%d) | Acc=%.4f | Macro-P=%.4f | Macro-R=%.4f | Macro-F1=%.4f | Macro-AUC=%.4f | mean_gate=%.3f",
        len(test_ds),
        metrics["accuracy"],
        metrics["precision_macro"],
        metrics["recall_macro"],
        metrics["f1_macro"],
        metrics["roc_auc_macro"],
        hybrid_summary["mean_test_cnn_gate"],
    )


if __name__ == "__main__":
    main()

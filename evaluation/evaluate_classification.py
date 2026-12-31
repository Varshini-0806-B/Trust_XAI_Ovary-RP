"""Evaluate trained classification baseline on held-out test set and generate plots."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from evaluation.classification_metrics import compute_classification_metrics
from models.classifiers import build_baseline_model
from preprocessing.dataset import MMOTUDataset
from preprocessing.transforms import denormalize_tensor
from utils.device import inspect_device
from utils.io_utils import ensure_dir, get_project_root, load_config, save_json
from utils.logging_utils import setup_logger
from utils.reproducibility import set_seed


def plot_training_curves(history_df: pd.DataFrame, model_title: str, output_path: Path) -> None:
    """Plot training/validation loss, accuracy, macro-F1, and ROC-AUC curves."""
    epochs = history_df["epoch"].to_numpy()
    best_idx = int(history_df["val_f1_macro"].idxmax())
    best_ep = int(history_df.loc[best_idx, "epoch"])
    best_f1 = float(history_df.loc[best_idx, "val_f1_macro"])

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    ax = axes[0]
    ax.plot(epochs, history_df["train_loss"], label="Train Loss", marker="o", markersize=3)
    ax.plot(epochs, history_df["val_loss"], label="Val Loss", marker="s", markersize=3)
    ax.set_title("Cross-Entropy Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1]
    ax.plot(epochs, history_df["train_acc"], label="Train Accuracy", marker="o", markersize=3)
    ax.plot(epochs, history_df["val_acc"], label="Val Accuracy", marker="s", markersize=3)
    ax.set_title("Classification Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[2]
    ax.plot(epochs, history_df["val_f1_macro"], label="Val Macro-F1", marker="o", markersize=3)
    ax.plot(epochs, history_df["val_roc_auc_macro"], label="Val Macro ROC-AUC", marker="^", markersize=3)
    ax.axvline(best_ep, color="gray", linestyle="--", alpha=0.7, label=f"Best Ep {best_ep} (F1={best_f1:.3f})")
    ax.set_title("Validation Macro-F1 & ROC-AUC")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend()

    fig.suptitle(f"{model_title} — Training & Validation Curves", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    model_title: str,
    output_path: Path,
) -> None:
    """Plot raw-count and row-normalized confusion matrix heatmap."""
    short_names = [c.replace("_", " ") for c in class_names]
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm.astype(np.float64) / row_sums

    fig, ax = plt.subplots(figsize=(9.5, 8.0))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalized Recall")

    ax.set_xticks(np.arange(len(short_names)))
    ax.set_yticks(np.arange(len(short_names)))
    ax.set_xticklabels(short_names, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticklabels(short_names, fontsize=8.5)
    ax.set_xlabel("Predicted Class", fontsize=10, fontweight="bold")
    ax.set_ylabel("True Class", fontsize=10, fontweight="bold")
    ax.set_title(f"{model_title} — Test Confusion Matrix (n={int(cm.sum())})", fontsize=12, fontweight="bold")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            pct = 100.0 * cm_norm[i, j]
            color = "white" if cm_norm[i, j] > 0.55 else "black"
            ax.text(j, i, f"{val}\n({pct:.0f}%)", ha="center", va="center", color=color, fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(
    roc_curves: dict[int, dict[str, np.ndarray]],
    class_names: list[str],
    macro_auc: float,
    model_title: str,
    output_path: Path,
) -> None:
    """Plot One-vs-Rest ROC curves for all classes plus macro average."""
    fig, ax = plt.subplots(figsize=(8.5, 7.0))
    cmap = plt.get_cmap("tab10")

    for cid in sorted(roc_curves.keys()):
        curve = roc_curves[cid]
        label = f"{cid}: {class_names[cid].replace('_', ' ')} (AUC={float(curve['auc'][0]):.3f})"
        ax.plot(curve["fpr"], curve["tpr"], lw=1.8, color=cmap(cid % 10), label=label)

    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Random Chance (AUC=0.500)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate", fontsize=10.5)
    ax.set_ylabel("True Positive Rate", fontsize=10.5)
    ax.set_title(f"{model_title} — Test Multi-Class ROC Curves (Macro AUC={macro_auc:.3f})", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_sample_predictions(
    samples: list[dict[str, Any]],
    model_title: str,
    output_path: Path,
) -> None:
    """Plot representative correct and misclassified test samples with confidence."""
    ncols = 4
    nrows = int(np.ceil(len(samples) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 3.8 * nrows), squeeze=False)

    for idx, item in enumerate(samples):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        ax.imshow(item["image"])
        correct = item["true_id"] == item["pred_id"]
        color = "#1b7837" if correct else "#b2182b"
        status = "CORRECT" if correct else "MISCLASSIFIED"
        ax.set_title(
            f"{item['sample_id']}.JPG [{status}]\nTrue: {item['true_name'].replace('_', ' ')}\nPred: {item['pred_name'].replace('_', ' ')} ({item['confidence']*100:.1f}%)",
            fontsize=8.5,
            color=color,
        )
        ax.axis("off")

    for empty in range(len(samples), nrows * ncols):
        r, c = divmod(empty, ncols)
        axes[r, c].axis("off")

    fig.suptitle(f"{model_title} — Test Set Sample Predictions", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def evaluate_model(model_key: str, checkpoint_path: Path | None = None, config_path: Path | None = None) -> dict[str, Any]:
    """Evaluate a trained classification baseline on the held-out test set."""
    project_root = get_project_root()
    cfg = load_config(config_path)
    cls_cfg = cfg["classification_baselines"]
    model_cfg = cls_cfg["models"][model_key]

    set_seed(int(cfg["project"]["seed"]), deterministic=bool(cfg["project"].get("deterministic", True)))
    device_info = inspect_device(
        preferred=str(cfg["device"].get("preferred", "auto")),
        cpu_threads=cfg["device"].get("cpu_threads"),
    )
    device = device_info.device
    logger = setup_logger(
        f"eval_{model_key}",
        log_dir=project_root / cfg["paths"]["logs"],
        log_file=f"{model_key}_training.log",
    )

    ckpt_path = checkpoint_path or (project_root / cfg["paths"]["checkpoints"] / f"{model_key}_best.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    data_cfg = ckpt.get("config", cfg)["data"]
    class_names = list(data_cfg["class_names"])

    model = build_baseline_model(
        model_key=model_key,
        num_classes=len(class_names),
        pretrained=False,  # Weights loaded directly from trained checkpoint
        drop_rate=float(model_cfg.get("drop_rate", 0.25)),
        drop_path_rate=float(model_cfg.get("drop_path_rate", 0.1)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    logger.info(
        "Loaded checkpoint %s (epoch=%d, best_val_f1=%.4f, best_val_acc=%.4f)",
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
        batch_size=int(model_cfg.get("batch_size", 16)),
        shuffle=False,
        num_workers=0,
    )

    mean = tuple(float(x) for x in data_cfg["preprocessing"]["normalize_mean"])
    std = tuple(float(x) for x in data_cfg["preprocessing"]["normalize_std"])

    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    pred_rows: list[dict[str, Any]] = []
    correct_pool: list[dict[str, Any]] = []
    wrong_pool: list[dict[str, Any]] = []

    with torch.no_grad():
        for batch in test_loader:
            images = batch["image"].to(device)
            labels = batch["label"].numpy()
            logits = model(images)
            probs = torch.softmax(logits, dim=1).cpu().numpy()

            all_probs.append(probs)
            all_targets.append(labels)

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

    # Single-sample inference verification check
    single_x, single_y = test_ds[0]["image"].unsqueeze(0).to(device), int(test_ds[0]["label"])
    with torch.no_grad():
        single_prob = torch.softmax(model(single_x), dim=1).cpu().numpy()[0]
    assert np.allclose(single_prob, all_probs[0][0], atol=1e-4)

    y_prob = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    metrics = compute_classification_metrics(y_true=y_true, y_prob=y_prob, class_names=class_names)

    tables_dir = ensure_dir(project_root / cfg["paths"]["results_tables"])
    pred_dir = ensure_dir(project_root / cfg["paths"]["results_predictions"])
    figs_dir = ensure_dir(project_root / cfg["paths"]["results_figures"])

    # Save metrics & reports
    serializable_metrics = {
        "model_key": model_key,
        "backbone_name": model.backbone_name,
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
        "per_class_roc_auc": metrics["per_class_roc_auc"],
        "confusion_matrix": metrics["confusion_matrix"],
    }
    save_json(serializable_metrics, tables_dir / f"{model_key}_test_metrics.json")
    pd.DataFrame(
        [{k: v for k, v in serializable_metrics.items() if not isinstance(v, (dict, list))}]
    ).to_csv(tables_dir / f"{model_key}_test_metrics.csv", index=False)

    (tables_dir / f"{model_key}_classification_report.txt").write_text(
        metrics["classification_report_text"], encoding="utf-8"
    )
    save_json(metrics["classification_report_dict"], tables_dir / f"{model_key}_classification_report.json")
    pd.DataFrame(pred_rows).to_csv(pred_dir / f"{model_key}_test_predictions.csv", index=False)

    # Generate all visualizations
    title_label = "EfficientNet-B0" if model_key == "efficientnet_b0" else "ViT-S/16 (vit_small_patch16_224)"
    hist_csv = tables_dir / f"{model_key}_history.csv"
    if hist_csv.exists():
        plot_training_curves(pd.read_csv(hist_csv), title_label, figs_dir / f"{model_key}_training_curves.png")

    plot_confusion_matrix(
        np.asarray(metrics["confusion_matrix"]),
        class_names,
        title_label,
        figs_dir / f"{model_key}_confusion_matrix.png",
    )
    plot_roc_curves(
        metrics["roc_curves"],
        class_names,
        metrics["roc_auc_macro"],
        title_label,
        figs_dir / f"{model_key}_roc_curves.png",
    )

    # Pick 4 high-confidence correct (diverse classes) + up to 4 misclassified samples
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
    plot_sample_predictions(selected_samples[:8], title_label, figs_dir / f"{model_key}_sample_predictions.png")

    logger.info(
        "Test Evaluation [%s] (n=%d) | Acc=%.4f | Macro-P=%.4f | Macro-R=%.4f | Macro-F1=%.4f | Macro-AUC=%.4f",
        model_key,
        len(test_ds),
        metrics["accuracy"],
        metrics["precision_macro"],
        metrics["recall_macro"],
        metrics["f1_macro"],
        metrics["roc_auc_macro"],
    )
    return serializable_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate classification baseline on held-out test set.")
    parser.add_argument("--model", type=str, required=True, choices=["efficientnet_b0", "vit_small"])
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    evaluate_model(model_key=args.model, checkpoint_path=args.checkpoint, config_path=args.config)


if __name__ == "__main__":
    main()

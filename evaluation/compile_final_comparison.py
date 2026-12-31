"""Compile final 4-way + ablation comparison across classification, segmentation, and reliability."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from uncertainty.calibration import (
    compute_brier_score,
    compute_ece,
    compute_nll,
    compute_risk_coverage,
)
from utils import ensure_dir, get_project_root, load_config, load_json, save_json


def _compute_reliability_from_pred_csv(csv_path: Path, n_bins: int = 15) -> dict[str, float]:
    df = pd.read_csv(csv_path)
    prob_cols = [c for c in df.columns if c.startswith("prob_")]
    probs = df[prob_cols].to_numpy(dtype=np.float64)
    probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
    y_true = df["true_class_id"].to_numpy(dtype=np.int64)
    entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)

    ece_res = compute_ece(probs, y_true, n_bins=n_bins)
    brier = compute_brier_score(probs, y_true)
    nll = compute_nll(probs, y_true)
    rc = compute_risk_coverage(probs, y_true, entropy)
    return {
        "ece": round(float(ece_res["ece"]), 4),
        "brier_score": round(float(brier), 4),
        "nll": round(float(nll), 4),
        "aurc": round(float(rc["aurc"]), 4),
    }


def compile_final_comparison(config_path: str | Path | None = None) -> dict[str, Any]:
    """Build final comparison tables, ablation study, and ablation plot."""
    root = get_project_root()
    cfg = load_config(config_path)
    n_bins = int(cfg["uncertainty"]["num_calibration_bins"])

    tables_dir = ensure_dir(root / cfg["paths"]["results_tables"])
    preds_dir = root / cfg["paths"]["results_predictions"]
    figs_dir = ensure_dir(root / cfg["paths"]["results_figures"])

    models_spec = [
        {
            "key": "efficientnet_b0",
            "display_name": "EfficientNet-B0 (CNN-only)",
            "ablation_stage": "1. CNN-only",
            "metrics_json": tables_dir / "efficientnet_b0_test_metrics.json",
            "pred_csv": preds_dir / "efficientnet_b0_test_predictions.csv",
        },
        {
            "key": "vit_small",
            "display_name": "ViT-S/16 (ViT-only)",
            "ablation_stage": "2. ViT-only",
            "metrics_json": tables_dir / "vit_small_test_metrics.json",
            "pred_csv": preds_dir / "vit_small_test_predictions.csv",
        },
        {
            "key": "hybrid_cnn_vit",
            "display_name": "Hybrid CNN-ViT",
            "ablation_stage": "3. CNN-ViT Hybrid",
            "metrics_json": tables_dir / "hybrid_cnn_vit_test_metrics.json",
            "pred_csv": preds_dir / "hybrid_cnn_vit_test_predictions.csv",
        },
        {
            "key": "seg_guided_hybrid",
            "display_name": "Seg-Guided Hybrid CNN-ViT",
            "ablation_stage": "4. Hybrid + Seg Guidance",
            "metrics_json": tables_dir / "seg_guided_hybrid_test_metrics.json",
            "pred_csv": preds_dir / "seg_guided_hybrid_test_predictions.csv",
        },
    ]

    comparison_rows: list[dict[str, Any]] = []
    for spec in models_spec:
        m = load_json(spec["metrics_json"])
        rel = _compute_reliability_from_pred_csv(spec["pred_csv"], n_bins=n_bins)
        comparison_rows.append(
            {
                "model": spec["display_name"],
                "ablation_stage": spec["ablation_stage"],
                "accuracy": round(float(m["accuracy"]), 4),
                "precision_macro": round(float(m["precision_macro"]), 4),
                "recall_macro": round(float(m["recall_macro"]), 4),
                "f1_macro": round(float(m["f1_macro"]), 4),
                "roc_auc_macro": round(float(m["roc_auc_macro"]), 4),
                "ece": rel["ece"],
                "brier_score": rel["brier_score"],
                "nll": rel["nll"],
                "aurc": rel["aurc"],
            }
        )

    # Add 5th ablation stage: Seg-Guided Hybrid + MC Dropout (T=20) + Temp Scaling
    unc_json = load_json(tables_dir / "uncertainty_calibration_metrics.json")
    test_cal = unc_json["test"]["calibrated"]
    trust = unc_json["test"]["trust_mechanism"]

    # Compute precision/recall/F1/ROC-AUC on full MC-calibrated test predictions
    unc_pred_df = pd.read_csv(preds_dir / "seg_guided_uncertainty_test_predictions.csv")
    from evaluation.classification_metrics import compute_classification_metrics

    prob_cols = [c for c in unc_pred_df.columns if c.startswith("prob_class_")]
    mc_metrics = compute_classification_metrics(
        y_true=unc_pred_df["true_label"].to_numpy(dtype=np.int64),
        y_prob=unc_pred_df[prob_cols].to_numpy(dtype=np.float64),
        class_names=list(cfg["data"]["class_names"]),
    )

    ablation_rows = list(comparison_rows) + [
        {
            "model": "Seg-Guided Hybrid + MC Dropout + Temp Scaling (Full Test)",
            "ablation_stage": "5a. Hybrid + Seg + Uncertainty (Full)",
            "accuracy": round(float(mc_metrics["accuracy"]), 4),
            "precision_macro": round(float(mc_metrics["precision_macro"]), 4),
            "recall_macro": round(float(mc_metrics["recall_macro"]), 4),
            "f1_macro": round(float(mc_metrics["f1_macro"]), 4),
            "roc_auc_macro": round(float(mc_metrics["roc_auc_macro"]), 4),
            "ece": round(float(test_cal["ece"]), 4),
            "brier_score": round(float(test_cal["brier_score"]), 4),
            "nll": round(float(test_cal["nll"]), 4),
            "aurc": round(float(test_cal["aurc"]), 4),
        },
        {
            "model": f"Seg-Guided Hybrid + Trust Gate (Cov={trust['test_coverage']:.1%})",
            "ablation_stage": "5b. Hybrid + Seg + Trust Gate (Selective)",
            "accuracy": round(float(trust["test_accepted_accuracy"]), 4),
            "precision_macro": None,
            "recall_macro": None,
            "f1_macro": None,
            "roc_auc_macro": None,
            "ece": None,
            "brier_score": None,
            "nll": None,
            "aurc": round(float(test_cal["aurc"]), 4),
        },
    ]

    seg_metrics = load_json(tables_dir / "segmentation_test_metrics.json")

    pd.DataFrame(comparison_rows).to_csv(
        tables_dir / "final_classification_reliability_comparison.csv", index=False
    )
    pd.DataFrame(ablation_rows).to_csv(
        tables_dir / "final_ablation_study.csv", index=False
    )
    payload = {
        "four_way_comparison": comparison_rows,
        "ablation_study": ablation_rows,
        "segmentation_attention_unet": seg_metrics,
        "uncertainty_trust_summary": {
            "fitted_temperature": unc_json["fitted_temperature"],
            "entropy_threshold": unc_json["entropy_threshold"],
            "test_coverage": trust["test_coverage"],
            "test_accepted_accuracy": trust["test_accepted_accuracy"],
            "test_flagged_count": trust["test_flagged_count"],
            "test_flagged_error_rate": trust["test_flagged_error_rate"],
        },
    }
    save_json(payload, tables_dir / "final_complete_evaluation.json")

    # Plot ablation comparison (Accuracy, Macro-F1, ECE, Brier)
    plot_rows = ablation_rows[:5]  # 5 full-test-set rows
    labels = ["CNN\n(EffNet)", "ViT\n(ViT-S)", "Hybrid\nCNN-ViT", "Seg-Guided\nHybrid", "Seg-Guided\n+ MC/Temp"]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    w = 0.26
    axes[0].bar(x - w, [r["accuracy"] for r in plot_rows], w, label="Accuracy")
    axes[0].bar(x, [r["f1_macro"] for r in plot_rows], w, label="Macro-F1")
    axes[0].bar(x + w, [r["roc_auc_macro"] for r in plot_rows], w, label="Macro-AUC")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylim(0.4, 1.0)
    axes[0].set_title("Ablation Study: Classification Performance (Test Set)")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    w2 = 0.32
    axes[1].bar(x - w2 / 2, [r["ece"] for r in plot_rows], w2, label="ECE (lower better)")
    axes[1].bar(x + w2 / 2, [r["brier_score"] for r in plot_rows], w2, label="Brier (lower better)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set_title("Ablation Study: Calibration & Reliability (Test Set)")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(figs_dir / "final_ablation_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    return payload


if __name__ == "__main__":
    compile_final_comparison()

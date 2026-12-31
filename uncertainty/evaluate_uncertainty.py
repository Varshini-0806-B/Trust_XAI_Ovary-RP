"""Evaluate MC Dropout uncertainty, temperature scaling, and trust thresholds.

Runs on the trained proposed Segmentation-Guided Hybrid CNN-ViT checkpoint
(`checkpoints/seg_guided_hybrid_best.pt`) using predicted segmentation masks:
- Fits temperature scaling and selects the uncertainty threshold strictly on
  validation data (`otu2d_val_with_pred_masks.csv`).
- Evaluates uncalibrated vs. calibrated metrics, calibration curves,
  uncertainty distributions, and risk-coverage on the untouched test set
  (`otu2d_test_with_pred_masks.csv`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from models.seg_guided_hybrid import build_seg_guided_hybrid_model
from preprocessing.seg_guided_dataset import SegGuidedMMOTUDataset
from uncertainty.calibration import (
    TemperatureScaler,
    compute_ece,
    evaluate_trust_decision,
    select_uncertainty_threshold_on_val,
    summarize_uncertainty_metrics,
)
from uncertainty.mc_dropout import (
    UNCERTAINTY_ELEVATED_MESSAGE,
    UNCERTAINTY_NORMAL_MESSAGE,
    mc_dropout_predict_batch,
)
from utils import (
    ensure_dir,
    get_project_root,
    inspect_device,
    load_config,
    save_json,
    set_seed,
    setup_logger,
)


def _collect_mc_logits(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_samples: int,
    use_backbone_cache: bool = True,
) -> dict[str, Any]:
    """Run MC Dropout inference across a DataLoader and collect raw logits."""
    all_logits: list[torch.Tensor] = []
    all_labels: list[np.ndarray] = []
    all_sample_ids: list[str] = []
    all_class_names: list[str] = []

    for batch in loader:
        orig_images = batch["orig_image"].to(device)
        tumor_images = batch["tumor_image"].to(device)
        labels = batch["label"].cpu().numpy()

        mc_out = mc_dropout_predict_batch(
            model=model,
            orig_images=orig_images,
            tumor_images=tumor_images,
            num_samples=num_samples,
            temperature=1.0,
            use_backbone_cache=use_backbone_cache,
        )
        all_logits.append(mc_out["logits_samples"].cpu())
        all_labels.append(labels)

        sample_ids = batch.get("sample_id", [])
        class_names = batch.get("class_name", [])
        all_sample_ids.extend([str(x) for x in sample_ids])
        all_class_names.extend([str(x) for x in class_names])

    logits_cat = torch.cat(all_logits, dim=0)
    labels_cat = np.concatenate(all_labels, axis=0)
    return {
        "mc_logits": logits_cat,
        "labels": labels_cat,
        "sample_ids": all_sample_ids,
        "class_names": all_class_names,
    }


def _plot_reliability_diagram(
    ax: plt.Axes,
    uncal_summary: dict[str, Any],
    cal_summary: dict[str, Any],
    title: str,
) -> None:
    """Plot reliability diagram comparing uncalibrated vs calibrated bins."""
    uncal_bins = [b for b in uncal_summary["reliability_bins"] if b["count"] > 0]
    cal_bins = [b for b in cal_summary["reliability_bins"] if b["count"] > 0]

    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="gray", label="Perfect calibration")

    if uncal_bins:
        ax.plot(
            [b["confidence"] for b in uncal_bins],
            [b["accuracy"] for b in uncal_bins],
            marker="o",
            linewidth=2,
            label=f"Uncalibrated (ECE={uncal_summary['ece']:.4f})",
        )
    if cal_bins:
        ax.plot(
            [b["confidence"] for b in cal_bins],
            [b["accuracy"] for b in cal_bins],
            marker="s",
            linewidth=2,
            label=f"Calibrated (ECE={cal_summary['ece']:.4f})",
        )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)


def _save_calibration_curves(
    val_uncal: dict[str, Any],
    val_cal: dict[str, Any],
    test_uncal: dict[str, Any],
    test_cal: dict[str, Any],
    out_path: Path,
) -> None:
    """Generate side-by-side validation & test reliability diagrams."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    _plot_reliability_diagram(
        axes[0],
        val_uncal,
        val_cal,
        "Validation Reliability Diagram",
    )
    _plot_reliability_diagram(
        axes[1],
        test_uncal,
        test_cal,
        "Test Reliability Diagram",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _save_uncertainty_distributions(
    test_cal: dict[str, Any],
    labels: np.ndarray,
    entropy_threshold: float,
    out_path: Path,
) -> None:
    """Plot predictive entropy & predictive variance for correct vs misclassified test cases."""
    preds = test_cal["preds"]
    correct = preds == labels
    entropy = test_cal["predictive_entropy"]
    variance = test_cal["predictive_variance"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].hist(
        entropy[correct],
        bins=20,
        alpha=0.65,
        density=True,
        label=f"Correct (n={int(correct.sum())})",
    )
    axes[0].hist(
        entropy[~correct],
        bins=20,
        alpha=0.65,
        density=True,
        label=f"Misclassified (n={int((~correct).sum())})",
    )
    axes[0].axvline(
        entropy_threshold,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Val Threshold ({entropy_threshold:.4f})",
    )
    axes[0].set_xlabel("Predictive Entropy")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Test Predictive Entropy Distribution")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].hist(
        variance[correct],
        bins=20,
        alpha=0.65,
        density=True,
        label=f"Correct (n={int(correct.sum())})",
    )
    axes[1].hist(
        variance[~correct],
        bins=20,
        alpha=0.65,
        density=True,
        label=f"Misclassified (n={int((~correct).sum())})",
    )
    axes[1].set_xlabel("Mean Predictive Variance")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Test Predictive Variance Distribution")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _save_risk_coverage_plot(
    test_rc: dict[str, Any],
    val_coverage_at_thr: float,
    test_coverage_at_thr: float,
    test_risk_at_thr: float,
    out_path: Path,
) -> None:
    """Plot risk-coverage and accuracy-coverage curves on the test set."""
    cov = np.array(test_rc["coverages"], dtype=float)
    risk = np.array(test_rc["risks"], dtype=float)
    acc = np.array(test_rc["accuracies"], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(cov, risk, linewidth=2, label=f"Test Risk-Coverage (AURC={test_rc['aurc']:.4f})")
    axes[0].scatter(
        [test_coverage_at_thr],
        [test_risk_at_thr],
        color="red",
        s=70,
        zorder=5,
        label=f"Val-Selected Threshold (cov={test_coverage_at_thr:.3f}, risk={test_risk_at_thr:.3f})",
    )
    axes[0].set_xlabel("Coverage (Fraction Accepted)")
    axes[0].set_ylabel("Selective Risk (Error Rate)")
    axes[0].set_title("Test Risk-Coverage Curve")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(cov, acc, linewidth=2, color="tab:green", label="Test Selective Accuracy")
    axes[1].scatter(
        [test_coverage_at_thr],
        [1.0 - test_risk_at_thr],
        color="red",
        s=70,
        zorder=5,
        label=f"Val Threshold (val cov={val_coverage_at_thr:.3f}, test acc={1.0 - test_risk_at_thr:.3f})",
    )
    axes[1].set_xlabel("Coverage (Fraction Accepted)")
    axes[1].set_ylabel("Selective Accuracy")
    axes[1].set_title("Test Selective Accuracy vs. Coverage")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _save_uncal_vs_cal_plot(
    val_uncal: dict[str, Any],
    val_cal: dict[str, Any],
    test_uncal: dict[str, Any],
    test_cal: dict[str, Any],
    out_path: Path,
) -> None:
    """Bar chart comparing ECE, Brier Score, and NLL before and after calibration."""
    metrics = ["ECE", "Brier Score", "NLL"]
    val_before = [val_uncal["ece"], val_uncal["brier_score"], val_uncal["nll"]]
    val_after = [val_cal["ece"], val_cal["brier_score"], val_cal["nll"]]
    test_before = [test_uncal["ece"], test_uncal["brier_score"], test_uncal["nll"]]
    test_after = [test_cal["ece"], test_cal["brier_score"], test_cal["nll"]]

    x = np.arange(len(metrics))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(x - width / 2, val_before, width, label="Uncalibrated (T=1.0)")
    axes[0].bar(x + width / 2, val_after, width, label="Calibrated")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics)
    axes[0].set_title("Validation Calibration Metrics")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].bar(x - width / 2, test_before, width, label="Uncalibrated (T=1.0)")
    axes[1].bar(x + width / 2, test_after, width, label="Calibrated")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(metrics)
    axes[1].set_title("Test Calibration Metrics")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_uncertainty_evaluation(
    config_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    mc_samples: int | None = None,
    min_coverage: float = 0.50,
) -> dict[str, Any]:
    """Run end-to-end MC Dropout & calibration evaluation on val and test splits."""
    root = get_project_root()
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    log_dir = ensure_dir(root / cfg["paths"]["logs"])
    logger = setup_logger(
        "uncertainty_evaluation",
        log_file=log_dir / "uncertainty_evaluation.log",
        level=cfg["logging"]["level"],
    )

    device_info = inspect_device(
        preferred=str(cfg["device"]["preferred"]),
        cpu_threads=cfg["device"].get("cpu_threads"),
    )
    device = device_info.device
    logger.info(
        "Device: %s (%s, cpu_threads=%s)",
        device,
        device_info.device_name,
        device_info.cpu_threads,
    )

    ckpt_file = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else root / cfg["paths"]["checkpoints"] / "seg_guided_hybrid_best.pt"
    )
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Trained checkpoint not found: {ckpt_file}")

    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
    model_cfg = ckpt.get("config", cfg)
    model = build_seg_guided_hybrid_model(model_cfg, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    logger.info(
        "Loaded checkpoint %s (epoch=%s)",
        ckpt_file,
        ckpt.get("epoch"),
    )

    uncertainty_cfg = cfg["uncertainty"]
    n_mc = int(mc_samples if mc_samples is not None else uncertainty_cfg["mc_dropout_samples"])
    n_bins = int(uncertainty_cfg["num_calibration_bins"])

    val_csv = root / "dataset" / "splits" / "otu2d_val_with_pred_masks.csv"
    test_csv = root / "dataset" / "splits" / "otu2d_test_with_pred_masks.csv"
    tumor_focus_cfg = model_cfg.get("tumor_focus", cfg.get("tumor_focus"))

    val_ds = SegGuidedMMOTUDataset(
        split_source=val_csv,
        data_cfg=model_cfg["data"],
        tumor_focus_cfg=tumor_focus_cfg,
        split="val",
        project_root=root,
        return_metadata=True,
        verify_files=True,
    )
    test_ds = SegGuidedMMOTUDataset(
        split_source=test_csv,
        data_cfg=model_cfg["data"],
        tumor_focus_cfg=tumor_focus_cfg,
        split="test",
        project_root=root,
        return_metadata=True,
        verify_files=True,
    )

    batch_size = int(cfg["data"]["batch_size"])
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    logger.info("Running MC Dropout (T=%d) on validation split (n=%d)...", n_mc, len(val_ds))
    val_mc = _collect_mc_logits(model, val_loader, device, num_samples=n_mc, use_backbone_cache=True)

    logger.info("Running MC Dropout (T=%d) on test split (n=%d)...", n_mc, len(test_ds))
    test_mc = _collect_mc_logits(model, test_loader, device, num_samples=n_mc, use_backbone_cache=True)

    # Fit TemperatureScaler strictly on validation MC logits
    scaler = TemperatureScaler(initial_temperature=1.0)
    fitted_temp = scaler.fit_on_validation(
        val_mc["mc_logits"],
        torch.tensor(val_mc["labels"], dtype=torch.long),
    )
    logger.info("Validation-fitted temperature: %.6f", fitted_temp)

    # Summarize uncalibrated (T=1.0) and calibrated (T=fitted_temp)
    val_uncal = summarize_uncertainty_metrics(val_mc["mc_logits"], val_mc["labels"], 1.0, n_bins=n_bins)
    val_cal = summarize_uncertainty_metrics(val_mc["mc_logits"], val_mc["labels"], fitted_temp, n_bins=n_bins)
    test_uncal = summarize_uncertainty_metrics(test_mc["mc_logits"], test_mc["labels"], 1.0, n_bins=n_bins)
    test_cal = summarize_uncertainty_metrics(test_mc["mc_logits"], test_mc["labels"], fitted_temp, n_bins=n_bins)

    # Select uncertainty threshold strictly on calibrated validation predictions
    threshold_info = select_uncertainty_threshold_on_val(
        val_probs=val_cal["probs"],
        val_true=val_mc["labels"],
        val_entropy=val_cal["predictive_entropy"],
        min_coverage=min_coverage,
    )
    entropy_threshold = float(threshold_info["entropy_threshold"])
    logger.info(
        "Validation-selected entropy threshold: %.6f (val_coverage=%.4f, val_accepted_acc=%.4f)",
        entropy_threshold,
        threshold_info["val_coverage"],
        threshold_info["val_accepted_accuracy"],
    )

    # Apply validation-selected threshold to test set
    test_probs = test_cal["probs"]
    test_preds = test_cal["preds"]
    test_labels = test_mc["labels"]
    test_entropy = test_cal["predictive_entropy"]
    test_variance = test_cal["predictive_variance"]
    test_confidence = test_cal["confidence"]

    flagged_list: list[bool] = []
    messages_list: list[str] = []
    for ent in test_entropy:
        is_flagged, msg = evaluate_trust_decision(float(ent), entropy_threshold)
        flagged_list.append(is_flagged)
        messages_list.append(msg)

    flagged_arr = np.array(flagged_list, dtype=bool)
    accepted_arr = ~flagged_arr
    test_coverage = float(np.mean(accepted_arr))
    test_correct = test_preds == test_labels
    test_accepted_acc = (
        float(np.mean(test_correct[accepted_arr])) if np.any(accepted_arr) else 0.0
    )
    test_flagged_err = (
        float(np.mean(~test_correct[flagged_arr])) if np.any(flagged_arr) else 0.0
    )
    test_risk_at_thr = 1.0 - test_accepted_acc

    # Save calibration parameters & trust config
    ckpt_dir = ensure_dir(root / cfg["paths"]["checkpoints"])
    calib_params = {
        "checkpoint": str(ckpt_file.relative_to(root)),
        "mc_dropout_samples": n_mc,
        "fitted_temperature": fitted_temp,
        "entropy_threshold": entropy_threshold,
        "min_coverage_constraint": min_coverage,
        "validation_threshold_selection": threshold_info,
        "elevated_uncertainty_message": UNCERTAINTY_ELEVATED_MESSAGE,
        "normal_uncertainty_message": UNCERTAINTY_NORMAL_MESSAGE,
        "clinical_disclaimer": (
            "Model confidence is a calibrated statistical score and must not be "
            "interpreted as a standalone clinical probability of disease."
        ),
    }
    save_json(calib_params, ckpt_dir / "seg_guided_calibration.json")

    # Save metrics tables
    tables_dir = ensure_dir(root / cfg["paths"]["results_tables"])
    summary_payload = {
        "checkpoint": str(ckpt_file.relative_to(root)),
        "mc_dropout_samples": n_mc,
        "fitted_temperature": fitted_temp,
        "entropy_threshold": entropy_threshold,
        "validation": {
            "n_samples": int(len(val_ds)),
            "uncalibrated": {
                "accuracy": val_uncal["accuracy"],
                "ece": val_uncal["ece"],
                "brier_score": val_uncal["brier_score"],
                "nll": val_uncal["nll"],
                "mean_predictive_entropy": val_uncal["mean_predictive_entropy"],
                "mean_predictive_variance": val_uncal["mean_predictive_variance"],
                "aurc": val_uncal["risk_coverage"]["aurc"],
            },
            "calibrated": {
                "accuracy": val_cal["accuracy"],
                "ece": val_cal["ece"],
                "brier_score": val_cal["brier_score"],
                "nll": val_cal["nll"],
                "mean_predictive_entropy": val_cal["mean_predictive_entropy"],
                "mean_predictive_variance": val_cal["mean_predictive_variance"],
                "aurc": val_cal["risk_coverage"]["aurc"],
            },
            "threshold_selection": threshold_info,
        },
        "test": {
            "n_samples": int(len(test_ds)),
            "uncalibrated": {
                "accuracy": test_uncal["accuracy"],
                "ece": test_uncal["ece"],
                "brier_score": test_uncal["brier_score"],
                "nll": test_uncal["nll"],
                "mean_predictive_entropy": test_uncal["mean_predictive_entropy"],
                "mean_predictive_variance": test_uncal["mean_predictive_variance"],
                "aurc": test_uncal["risk_coverage"]["aurc"],
            },
            "calibrated": {
                "accuracy": test_cal["accuracy"],
                "ece": test_cal["ece"],
                "brier_score": test_cal["brier_score"],
                "nll": test_cal["nll"],
                "mean_predictive_entropy": test_cal["mean_predictive_entropy"],
                "mean_predictive_variance": test_cal["mean_predictive_variance"],
                "aurc": test_cal["risk_coverage"]["aurc"],
            },
            "trust_mechanism": {
                "entropy_threshold": entropy_threshold,
                "test_coverage": test_coverage,
                "test_accepted_count": int(accepted_arr.sum()),
                "test_accepted_accuracy": test_accepted_acc,
                "test_flagged_count": int(flagged_arr.sum()),
                "test_flagged_error_rate": test_flagged_err,
            },
        },
    }
    save_json(summary_payload, tables_dir / "uncertainty_calibration_metrics.json")

    rows = []
    for split_name, uncal_d, cal_d in [
        ("validation", val_uncal, val_cal),
        ("test", test_uncal, test_cal),
    ]:
        for mode_name, d in [("uncalibrated", uncal_d), ("calibrated", cal_d)]:
            rows.append(
                {
                    "split": split_name,
                    "mode": mode_name,
                    "temperature": 1.0 if mode_name == "uncalibrated" else fitted_temp,
                    "accuracy": d["accuracy"],
                    "ece": d["ece"],
                    "brier_score": d["brier_score"],
                    "nll": d["nll"],
                    "mean_predictive_entropy": d["mean_predictive_entropy"],
                    "mean_predictive_variance": d["mean_predictive_variance"],
                    "aurc": d["risk_coverage"]["aurc"],
                }
            )
    pd.DataFrame(rows).to_csv(tables_dir / "uncertainty_calibration_metrics.csv", index=False)

    test_rc = test_cal["risk_coverage"]
    pd.DataFrame(
        {
            "coverage": test_rc["coverages"],
            "risk": test_rc["risks"],
            "accuracy": test_rc["accuracies"],
            "uncertainty_threshold": test_rc["sorted_uncertainty"],
        }
    ).to_csv(tables_dir / "uncertainty_risk_coverage.csv", index=False)

    # Save per-sample test predictions with uncertainty & trust flag
    preds_dir = ensure_dir(root / cfg["paths"]["results_predictions"])
    pred_df = pd.DataFrame(
        {
            "sample_id": test_mc["sample_ids"],
            "true_label": test_labels,
            "true_class": test_mc["class_names"],
            "pred_label": test_preds,
            "correct": test_correct,
            "calibrated_confidence": test_confidence,
            "uncalibrated_confidence": test_uncal["confidence"],
            "predictive_entropy": test_entropy,
            "predictive_variance": test_variance,
            "expected_entropy": test_entropy - test_cal["mutual_information"],
            "mutual_information": test_cal["mutual_information"],
            "uncertainty_flagged": flagged_arr,
            "trust_message": messages_list,
        }
    )
    for c_idx in range(test_probs.shape[1]):
        pred_df[f"prob_class_{c_idx}"] = test_probs[:, c_idx]
    pred_df.to_csv(preds_dir / "seg_guided_uncertainty_test_predictions.csv", index=False)

    # Generate plots
    figs_dir = ensure_dir(root / cfg["paths"]["results_figures"])
    _save_calibration_curves(
        val_uncal, val_cal, test_uncal, test_cal,
        figs_dir / "uncertainty_calibration_curves.png",
    )
    _save_uncertainty_distributions(
        test_cal, test_labels, entropy_threshold,
        figs_dir / "uncertainty_distributions.png",
    )
    _save_risk_coverage_plot(
        test_rc,
        val_coverage_at_thr=float(threshold_info["val_coverage"]),
        test_coverage_at_thr=test_coverage,
        test_risk_at_thr=test_risk_at_thr,
        out_path=figs_dir / "uncertainty_risk_coverage.png",
    )
    _save_uncal_vs_cal_plot(
        val_uncal, val_cal, test_uncal, test_cal,
        figs_dir / "uncertainty_uncal_vs_cal.png",
    )

    logger.info(
        "Test Uncalibrated -> ECE=%.4f, Brier=%.4f, NLL=%.4f",
        test_uncal["ece"], test_uncal["brier_score"], test_uncal["nll"],
    )
    logger.info(
        "Test Calibrated   -> ECE=%.4f, Brier=%.4f, NLL=%.4f",
        test_cal["ece"], test_cal["brier_score"], test_cal["nll"],
    )
    logger.info(
        "Test Trust Gate   -> coverage=%.4f, accepted_acc=%.4f, flagged=%d/%d (flagged_err=%.4f)",
        test_coverage, test_accepted_acc, int(flagged_arr.sum()), len(test_ds), test_flagged_err,
    )
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate uncertainty & calibration.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--mc-samples", type=int, default=None)
    parser.add_argument("--min-coverage", type=float, default=0.50)
    args = parser.parse_args()
    run_uncertainty_evaluation(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        mc_samples=args.mc_samples,
        min_coverage=args.min_coverage,
    )


if __name__ == "__main__":
    main()

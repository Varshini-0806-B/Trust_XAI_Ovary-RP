"""Post-hoc Temperature Scaling, calibration metrics, risk-coverage, and trust thresholding."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from uncertainty.mc_dropout import (
    UNCERTAINTY_ELEVATED_MESSAGE,
    UNCERTAINTY_NORMAL_MESSAGE,
    compute_mc_statistics,
)


class TemperatureScaler(nn.Module):
    """Post-hoc Temperature Scaling fitted strictly on validation logits."""

    def __init__(self, initial_temperature: float = 1.0) -> None:
        super().__init__()
        self.log_temperature = nn.Parameter(
            torch.tensor([float(np.log(max(1e-4, initial_temperature)))], dtype=torch.float32)
        )

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temperature).clamp(min=0.05, max=20.0).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = torch.exp(self.log_temperature).clamp(min=0.05, max=20.0)
        return logits / temp

    def fit_on_validation(
        self,
        val_mc_logits: torch.Tensor,
        val_labels: torch.Tensor,
        max_iter: int = 100,
    ) -> float:
        """Fit optimal temperature minimizing validation NLL (supports (N, C) or (N, T, C) logits)."""
        nll_loss = nn.NLLLoss()
        labels = val_labels.long().to(val_mc_logits.device)

        optimizer = optim.LBFGS([self.log_temperature], lr=0.05, max_iter=max_iter)

        def _closure() -> torch.Tensor:
            optimizer.zero_grad()
            temp = torch.exp(self.log_temperature).clamp(min=0.05, max=20.0)
            if val_mc_logits.ndim == 3:
                probs = torch.softmax(val_mc_logits / temp, dim=-1).mean(dim=1)
                log_probs = torch.log(probs.clamp(min=1e-12))
            else:
                log_probs = torch.log_softmax(val_mc_logits / temp, dim=-1)
            loss = nll_loss(log_probs, labels)
            loss.backward()
            return loss

        optimizer.step(_closure)
        return self.temperature


def compute_ece(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE), MCE, and reliability bin statistics."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    mce = 0.0
    bins_data: list[dict[str, float | int]] = []

    for b in range(int(n_bins)):
        low, high = float(bin_boundaries[b]), float(bin_boundaries[b + 1])
        if b == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        count = int(in_bin.sum())
        if count > 0:
            acc_bin = float(accuracies[in_bin].mean())
            conf_bin = float(confidences[in_bin].mean())
            gap = abs(acc_bin - conf_bin)
            ece += (count / len(y_true)) * gap
            mce = max(mce, gap)
        else:
            acc_bin = 0.0
            conf_bin = 0.5 * (low + high)
            gap = 0.0

        bins_data.append(
            {
                "bin_low": low,
                "bin_high": high,
                "count": count,
                "accuracy": acc_bin,
                "confidence": conf_bin,
                "gap": gap,
            }
        )

    return {"ece": float(ece), "mce": float(mce), "bins": bins_data}


def compute_brier_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Compute multi-class Brier score: mean squared error of probability vectors."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    num_classes = probs.shape[1]
    one_hot = np.eye(num_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_nll(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Compute Negative Log-Likelihood (cross-entropy) from probability matrix."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    true_probs = np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    return float(-np.mean(np.log(true_probs)))


def compute_risk_coverage(
    probs: np.ndarray,
    y_true: np.ndarray,
    uncertainty_scores: np.ndarray,
) -> dict[str, Any]:
    """Compute selective risk vs coverage curve ordered by ascending uncertainty."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    uncertainty = np.asarray(uncertainty_scores, dtype=np.float64)

    preds = np.argmax(probs, axis=1)
    errors = (preds != y_true).astype(np.float64)

    order = np.argsort(uncertainty, kind="mergesort")
    sorted_errors = errors[order]
    sorted_unc = uncertainty[order]
    n = len(sorted_errors)

    cum_errors = np.cumsum(sorted_errors)
    counts = np.arange(1, n + 1, dtype=np.float64)
    coverages = counts / float(n)
    risks = cum_errors / counts
    accuracies = 1.0 - risks

    aurc = float(np.trapezoid(risks, coverages) if hasattr(np, "trapezoid") else np.trapz(risks, coverages))

    return {
        "coverages": coverages,
        "risks": risks,
        "accuracies": accuracies,
        "sorted_uncertainty": sorted_unc,
        "aurc": aurc,
        "full_accuracy": float(accuracies[-1]),
        "full_risk": float(risks[-1]),
    }


def select_uncertainty_threshold_on_val(
    val_probs: np.ndarray,
    val_true: np.ndarray,
    val_entropy: np.ndarray,
    min_coverage: float = 0.50,
) -> dict[str, Any]:
    """Select predictive entropy threshold strictly on validation set.

    Maximizes Youden's J statistic (TPR - FPR) for detecting misclassified samples
    while enforcing at least `min_coverage` retention on validation predictions.
    """
    val_probs = np.asarray(val_probs, dtype=np.float64)
    val_true = np.asarray(val_true, dtype=np.int64)
    val_entropy = np.asarray(val_entropy, dtype=np.float64)

    preds = np.argmax(val_probs, axis=1)
    is_error = (preds != val_true).astype(np.int64)
    is_correct = 1 - is_error

    # Candidate thresholds across validation entropy quantiles
    candidates = np.unique(np.quantile(val_entropy, np.linspace(0.20, 0.95, 76)))
    best_score = -float("inf")
    best_thresh = float(np.median(val_entropy))
    best_stats: dict[str, Any] = {}

    for th in candidates:
        accepted = val_entropy <= th
        flagged = val_entropy > th
        coverage = float(accepted.mean())
        if coverage < min_coverage or int(accepted.sum()) == 0 or int(flagged.sum()) == 0:
            continue

        # Error-detection TPR (fraction of errors flagged) vs FPR (fraction of correct flagged)
        tpr = float((flagged & (is_error == 1)).sum()) / max(1, int(is_error.sum()))
        fpr = float((flagged & (is_correct == 1)).sum()) / max(1, int(is_correct.sum()))
        youden_j = tpr - fpr

        accepted_acc = float((preds[accepted] == val_true[accepted]).mean())
        flagged_err_rate = float((preds[flagged] != val_true[flagged]).mean())

        if youden_j > best_score:
            best_score = youden_j
            best_thresh = float(th)
            best_stats = {
                "threshold_metric": "predictive_entropy",
                "entropy_threshold": best_thresh,
                "selection_criterion": "validation_youden_j_with_min_coverage",
                "min_coverage_constraint": float(min_coverage),
                "val_youden_j": round(youden_j, 4),
                "val_error_recall_tpr": round(tpr, 4),
                "val_false_flag_rate_fpr": round(fpr, 4),
                "val_coverage": round(coverage, 4),
                "val_accepted_accuracy": round(accepted_acc, 4),
                "val_flagged_error_rate": round(flagged_err_rate, 4),
                "val_full_accuracy": round(float((preds == val_true).mean()), 4),
            }

    if not best_stats:
        # Safe fallback at 75th percentile of validation entropy
        best_thresh = float(np.quantile(val_entropy, 0.75))
        accepted = val_entropy <= best_thresh
        best_stats = {
            "threshold_metric": "predictive_entropy",
            "entropy_threshold": best_thresh,
            "selection_criterion": "validation_75th_percentile_fallback",
            "min_coverage_constraint": float(min_coverage),
            "val_coverage": round(float(accepted.mean()), 4),
            "val_accepted_accuracy": round(float((preds[accepted] == val_true[accepted]).mean()), 4),
            "val_full_accuracy": round(float((preds == val_true).mean()), 4),
        }

    best_stats["elevated_uncertainty_message"] = UNCERTAINTY_ELEVATED_MESSAGE
    best_stats["normal_uncertainty_message"] = UNCERTAINTY_NORMAL_MESSAGE
    return best_stats


def evaluate_trust_decision(
    predictive_entropy: float,
    entropy_threshold: float,
) -> tuple[bool, str]:
    """Flag elevated uncertainty predictions for mandatory expert review."""
    is_uncertain = bool(float(predictive_entropy) > float(entropy_threshold))
    msg = UNCERTAINTY_ELEVATED_MESSAGE if is_uncertain else UNCERTAINTY_NORMAL_MESSAGE
    return is_uncertain, msg


def summarize_uncertainty_metrics(
    mc_logits: torch.Tensor,
    labels: np.ndarray,
    temperature: float,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute full calibration + uncertainty metrics for given MC logits and temperature."""
    stats = compute_mc_statistics(mc_logits, temperature=temperature)
    probs = stats["mean_probs"].cpu().numpy()
    preds = stats["pred_class"].cpu().numpy()
    conf = stats["confidence"].cpu().numpy()
    var = stats["predictive_variance"].cpu().numpy()
    ent = stats["predictive_entropy"].cpu().numpy()
    mi = stats["mutual_information"].cpu().numpy()

    labels = np.asarray(labels, dtype=np.int64)
    correct = preds == labels

    ece_res = compute_ece(probs, labels, n_bins=n_bins)
    brier = compute_brier_score(probs, labels)
    nll = compute_nll(probs, labels)
    rc = compute_risk_coverage(probs, labels, ent)

    return {
        "temperature": float(temperature),
        "accuracy": float(correct.mean()),
        "ece": float(ece_res["ece"]),
        "mce": float(ece_res["mce"]),
        "brier_score": float(brier),
        "nll": float(nll),
        "aurc": float(rc["aurc"]),
        "mean_confidence": float(conf.mean()),
        "mean_predictive_entropy": float(ent.mean()),
        "mean_predictive_entropy_correct": float(ent[correct].mean()) if correct.any() else 0.0,
        "mean_predictive_entropy_wrong": float(ent[~correct].mean()) if (~correct).any() else 0.0,
        "mean_predictive_variance": float(var.mean()),
        "mean_predictive_variance_correct": float(var[correct].mean()) if correct.any() else 0.0,
        "mean_predictive_variance_wrong": float(var[~correct].mean()) if (~correct).any() else 0.0,
        "mean_mutual_information": float(mi.mean()),
        "probs": probs,
        "preds": preds,
        "confidence": conf,
        "predictive_variance": var,
        "predictive_entropy": ent,
        "mutual_information": mi,
        "correct": correct,
        "reliability_bins": ece_res["bins"],
        "risk_coverage": rc,
    }

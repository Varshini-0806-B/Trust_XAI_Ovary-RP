"""Segmentation evaluation metrics: Dice, IoU, Precision, Recall, Specificity."""

from __future__ import annotations

import numpy as np
import torch


def compute_batch_confusion(
    logits_or_probs: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    from_logits: bool = True,
) -> dict[str, np.ndarray]:
    """Compute per-sample TP, FP, FN, TN arrays for a batch."""
    probs = torch.sigmoid(logits_or_probs) if from_logits else logits_or_probs
    if probs.ndim == 4 and probs.shape[1] == 1:
        probs = probs.squeeze(1)
    if targets.ndim == 4 and targets.shape[1] == 1:
        targets = targets.squeeze(1)

    preds = (probs >= threshold).bool()
    gt = (targets > 0).bool()

    preds_flat = preds.reshape(preds.size(0), -1)
    gt_flat = gt.reshape(gt.size(0), -1)

    tp = (preds_flat & gt_flat).sum(dim=1).cpu().numpy().astype(np.float64)
    fp = (preds_flat & ~gt_flat).sum(dim=1).cpu().numpy().astype(np.float64)
    fn = (~preds_flat & gt_flat).sum(dim=1).cpu().numpy().astype(np.float64)
    tn = (~preds_flat & ~gt_flat).sum(dim=1).cpu().numpy().astype(np.float64)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def metrics_from_confusion(
    tp: np.ndarray,
    fp: np.ndarray,
    fn: np.ndarray,
    tn: np.ndarray,
    eps: float = 1e-7,
) -> dict[str, float]:
    """Compute per-sample mean metrics and global (micro) segmentation metrics."""
    dice_per_sample = np.where((2.0 * tp + fp + fn) > 0, (2.0 * tp) / (2.0 * tp + fp + fn + eps), 1.0)
    iou_per_sample = np.where((tp + fp + fn) > 0, tp / (tp + fp + fn + eps), 1.0)
    prec_per_sample = np.where((tp + fp) > 0, tp / (tp + fp + eps), 0.0)
    rec_per_sample = np.where((tp + fn) > 0, tp / (tp + fn + eps), 1.0)
    spec_per_sample = np.where((tn + fp) > 0, tn / (tn + fp + eps), 1.0)

    tp_g, fp_g, fn_g, tn_g = float(tp.sum()), float(fp.sum()), float(fn.sum()), float(tn.sum())

    return {
        "dice": float(np.mean(dice_per_sample)),
        "dice_std": float(np.std(dice_per_sample)),
        "iou": float(np.mean(iou_per_sample)),
        "iou_std": float(np.std(iou_per_sample)),
        "precision": float(np.mean(prec_per_sample)),
        "recall": float(np.mean(rec_per_sample)),
        "specificity": float(np.mean(spec_per_sample)),
        "global_dice": float((2.0 * tp_g) / (2.0 * tp_g + fp_g + fn_g + eps)),
        "global_iou": float(tp_g / (tp_g + fp_g + fn_g + eps)),
        "global_precision": float(tp_g / (tp_g + fp_g + eps)),
        "global_recall": float(tp_g / (tp_g + fn_g + eps)),
        "global_specificity": float(tn_g / (tn_g + fp_g + eps)),
    }


def compute_per_sample_metrics(
    tp: np.ndarray,
    fp: np.ndarray,
    fn: np.ndarray,
    tn: np.ndarray,
    eps: float = 1e-7,
) -> dict[str, np.ndarray]:
    """Return element-wise arrays of Dice, IoU, Precision, Recall, Specificity."""
    return {
        "dice": np.where((2.0 * tp + fp + fn) > 0, (2.0 * tp) / (2.0 * tp + fp + fn + eps), 1.0),
        "iou": np.where((tp + fp + fn) > 0, tp / (tp + fp + fn + eps), 1.0),
        "precision": np.where((tp + fp) > 0, tp / (tp + fp + eps), 0.0),
        "recall": np.where((tp + fn) > 0, tp / (tp + fn + eps), 1.0),
        "specificity": np.where((tn + fp) > 0, tn / (tn + fp + eps), 1.0),
    }

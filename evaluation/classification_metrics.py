"""Classification evaluation metrics: Accuracy, Precision, Recall, F1, ROC-AUC, CM."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Compute comprehensive multi-class classification metrics and ROC data."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = np.argmax(y_prob, axis=1)
    num_classes = len(class_names)
    labels = list(range(num_classes))

    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))

    prec_weighted = float(precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
    rec_weighted = float(recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=list(class_names),
        digits=4,
        zero_division=0,
    )

    # Multi-class OvR ROC-AUC (only over classes present in y_true)
    present_classes = sorted(set(y_true.tolist()))
    per_class_auc: dict[str, float] = {}
    roc_curves: dict[int, dict[str, np.ndarray]] = {}

    y_bin = label_binarize(y_true, classes=labels)
    if len(present_classes) == num_classes and num_classes > 2:
        roc_auc_macro = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
        roc_auc_weighted = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted"))
    elif len(present_classes) >= 2:
        # Fallback when a mini-batch/subset lacks some classes
        valid_aucs = []
        for cid in present_classes:
            fpr, tpr, _ = roc_curve(y_bin[:, cid], y_prob[:, cid])
            valid_aucs.append(float(auc(fpr, tpr)))
        roc_auc_macro = float(np.mean(valid_aucs)) if valid_aucs else 0.0
        roc_auc_weighted = roc_auc_macro
    else:
        roc_auc_macro = 0.0
        roc_auc_weighted = 0.0

    for cid, cname in enumerate(class_names):
        if y_bin[:, cid].sum() > 0 and (len(y_true) - y_bin[:, cid].sum()) > 0:
            fpr, tpr, _ = roc_curve(y_bin[:, cid], y_prob[:, cid])
            c_auc = float(auc(fpr, tpr))
            per_class_auc[cname] = c_auc
            roc_curves[cid] = {"fpr": fpr, "tpr": tpr, "auc": np.array([c_auc])}

    return {
        "accuracy": acc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_macro,
        "precision_weighted": prec_weighted,
        "recall_weighted": rec_weighted,
        "f1_weighted": f1_weighted,
        "roc_auc_macro": roc_auc_macro,
        "roc_auc_weighted": roc_auc_weighted,
        "per_class_roc_auc": per_class_auc,
        "confusion_matrix": cm.tolist(),
        "classification_report_dict": report_dict,
        "classification_report_text": report_text,
        "roc_curves": roc_curves,
    }

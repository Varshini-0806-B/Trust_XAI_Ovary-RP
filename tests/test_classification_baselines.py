"""Unit tests for classification baselines, metrics, and checkpoint inference."""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import torch

from evaluation.classification_metrics import compute_classification_metrics
from models.classifiers import build_baseline_model
from training.train_classification import build_cls_scheduler, save_cls_checkpoint
from utils.io_utils import load_config


def test_baseline_models_head_replacement_and_forward() -> None:
    """Verify EfficientNet-B0 and ViT-S/16 replace heads with 8-class outputs and backprop."""
    for key in ("efficientnet_b0", "vit_small"):
        model = build_baseline_model(key, num_classes=8, pretrained=False, drop_rate=0.25)
        x = torch.randn(2, 3, 224, 224)
        logits = model(x)
        assert logits.shape == (2, 8)
        assert model.classifier[-1].out_features == 8

        groups = model.get_parameter_groups(base_lr=5e-4, backbone_lr_multiplier=0.25, weight_decay=1e-4)
        assert len(groups) == 4
        assert groups[0]["lr"] < groups[2]["lr"]

        logits.sum().backward()
        assert model.classifier[-1].weight.grad is not None


def test_classification_metrics_output() -> None:
    """Verify accuracy, macro-F1, ROC-AUC, confusion matrix, and classification report."""
    class_names = ["A", "B", "C"]
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_prob = np.array(
        [
            [0.85, 0.10, 0.05],
            [0.80, 0.15, 0.05],
            [0.10, 0.80, 0.10],
            [0.20, 0.70, 0.10],
            [0.05, 0.15, 0.80],
            [0.05, 0.10, 0.85],
        ]
    )
    m = compute_classification_metrics(y_true, y_prob, class_names)
    assert abs(m["accuracy"] - 1.0) < 1e-6
    assert abs(m["f1_macro"] - 1.0) < 1e-6
    assert abs(m["roc_auc_macro"] - 1.0) < 1e-6
    assert np.array_equal(np.asarray(m["confusion_matrix"]), np.diag([2, 2, 2]))
    assert "macro avg" in m["classification_report_dict"]


def test_classification_checkpoint_inference_roundtrip() -> None:
    """Verify saving and loading a classification checkpoint reproduces identical inference."""
    cfg = load_config()
    model = build_baseline_model("efficientnet_b0", num_classes=8, pretrained=False)
    model.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    sched = build_cls_scheduler(opt, cfg["classification_baselines"]["models"]["efficientnet_b0"])

    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        expected = model(x)

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "cls_test.pt"
        save_cls_checkpoint(
            path=ckpt_path,
            model_key="efficientnet_b0",
            epoch=2,
            model=model,
            optimizer=opt,
            scheduler=sched,
            best_val_f1=0.65,
            best_val_acc=0.70,
            epochs_no_improve=0,
            history=[{"epoch": 2, "val_f1_macro": 0.65}],
            cfg=cfg,
        )
        loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model2 = build_baseline_model("efficientnet_b0", num_classes=8, pretrained=False)
        model2.load_state_dict(loaded["model_state_dict"])
        model2.eval()
        with torch.no_grad():
            actual = model2(x)
        assert torch.allclose(expected, actual, atol=1e-6)

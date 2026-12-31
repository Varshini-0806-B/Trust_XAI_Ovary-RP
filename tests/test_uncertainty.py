"""Tests for MC Dropout uncertainty estimation, temperature scaling, and trust mechanism."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from models.seg_guided_hybrid import build_seg_guided_hybrid_model
from uncertainty.calibration import (
    TemperatureScaler,
    compute_brier_score,
    compute_ece,
    compute_nll,
    compute_risk_coverage,
    evaluate_trust_decision,
    select_uncertainty_threshold_on_val,
    summarize_uncertainty_metrics,
)
from uncertainty.mc_dropout import (
    UNCERTAINTY_ELEVATED_MESSAGE,
    UNCERTAINTY_NORMAL_MESSAGE,
    compute_mc_statistics,
    enable_mc_dropout,
    mc_dropout_predict_batch,
)
from utils import get_project_root, load_config


class _DummyNetWithNormAndDropout(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(3)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.drop = nn.Dropout(p=0.5)
        self.fc = nn.Linear(3, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pool(self.bn(x)).flatten(1)
        return self.fc(self.drop(h))


def test_enable_mc_dropout_preserves_norm_eval() -> None:
    model = _DummyNetWithNormAndDropout()
    enabled = enable_mc_dropout(model)
    assert "drop" in enabled
    assert model.drop.training is True
    assert model.bn.training is False
    assert model.fc.training is False


def test_mc_dropout_statistics_and_stochasticity() -> None:
    torch.manual_seed(42)
    # 2 samples, 10 MC passes, 3 classes
    logits = torch.randn(2, 10, 3)
    stats = compute_mc_statistics(logits, temperature=1.0)
    assert stats["mean_probs"].shape == (2, 3)
    assert torch.allclose(stats["mean_probs"].sum(dim=-1), torch.ones(2), atol=1e-5)
    assert torch.all(stats["predictive_variance"] > 0.0)
    assert torch.all(stats["predictive_entropy"] > 0.0)
    assert torch.all(stats["mutual_information"] >= 0.0)


def test_temperature_scaler_reduces_nll_on_overconfident_val_logits() -> None:
    torch.manual_seed(7)
    # Construct overconfident logits on validation set
    labels = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1], dtype=torch.long)
    base = torch.zeros(8, 3)
    for i, y in enumerate(labels):
        base[i, y] = 3.0
    # Make two examples confidently wrong so T > 1.0 reduces NLL
    base[0] = torch.tensor([0.0, 5.0, 0.0])
    base[1] = torch.tensor([0.0, 0.0, 5.0])
    mc_logits = base.unsqueeze(1).repeat(1, 5, 1)

    nll_before = compute_nll(
        torch.softmax(base, dim=-1).numpy(),
        labels.numpy(),
    )
    scaler = TemperatureScaler(initial_temperature=1.0)
    temp = scaler.fit_on_validation(mc_logits, labels)
    nll_after = compute_nll(
        torch.softmax(base / temp, dim=-1).numpy(),
        labels.numpy(),
    )
    assert temp > 1.0
    assert nll_after < nll_before


def test_calibration_metrics_and_trust_threshold_selection() -> None:
    probs = np.array(
        [
            [0.90, 0.10],
            [0.85, 0.15],
            [0.55, 0.45],
            [0.52, 0.48],
        ],
        dtype=float,
    )
    y_true = np.array([0, 0, 1, 1], dtype=int)
    entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=-1)

    ece_res = compute_ece(probs, y_true, n_bins=5)
    assert 0.0 <= ece_res["ece"] <= 1.0
    brier = compute_brier_score(probs, y_true)
    assert 0.0 <= brier <= 2.0

    rc = compute_risk_coverage(probs, y_true, entropy)
    assert rc["aurc"] >= 0.0
    assert len(rc["coverages"]) == len(probs)

    thr_info = select_uncertainty_threshold_on_val(probs, y_true, entropy, min_coverage=0.50)
    assert thr_info["val_coverage"] >= 0.50

    flagged, msg_flagged = evaluate_trust_decision(
        predictive_entropy=thr_info["entropy_threshold"] + 0.1,
        entropy_threshold=thr_info["entropy_threshold"],
    )
    assert flagged is True
    assert msg_flagged == UNCERTAINTY_ELEVATED_MESSAGE

    not_flagged, msg_ok = evaluate_trust_decision(
        predictive_entropy=max(0.0, thr_info["entropy_threshold"] - 0.1),
        entropy_threshold=thr_info["entropy_threshold"],
    )
    assert not_flagged is False
    assert msg_ok == UNCERTAINTY_NORMAL_MESSAGE


def test_real_checkpoint_mc_dropout_and_cache_equivalence() -> None:
    root = get_project_root()
    ckpt_path = root / "checkpoints" / "seg_guided_hybrid_best.pt"
    assert ckpt_path.exists(), f"Missing checkpoint: {ckpt_path}"

    cfg = load_config()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = ckpt.get("config", cfg)
    model = build_seg_guided_hybrid_model(model_cfg, pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])

    torch.manual_seed(123)
    orig = torch.randn(2, 3, 224, 224)
    tumor = torch.randn(2, 3, 224, 224)

    torch.manual_seed(999)
    out_cached = mc_dropout_predict_batch(
        model, orig, tumor, num_samples=3, temperature=1.0, use_backbone_cache=True
    )
    torch.manual_seed(999)
    out_full = mc_dropout_predict_batch(
        model, orig, tumor, num_samples=3, temperature=1.0, use_backbone_cache=False
    )

    assert out_cached["logits_samples"].shape == (2, 3, 8)
    assert torch.allclose(out_cached["logits_samples"], out_full["logits_samples"], atol=1e-5)
    assert torch.all(out_cached["predictive_variance"] > 0.0)

    summary = summarize_uncertainty_metrics(
        out_cached["logits_samples"], np.array([0, 1], dtype=int), temperature=1.0, n_bins=5
    )
    assert "ece" in summary and "brier_score" in summary and "risk_coverage" in summary

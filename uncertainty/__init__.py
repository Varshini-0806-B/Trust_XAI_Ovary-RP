"""Uncertainty quantification and confidence calibration package."""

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

__all__ = [
    "TemperatureScaler",
    "UNCERTAINTY_ELEVATED_MESSAGE",
    "UNCERTAINTY_NORMAL_MESSAGE",
    "compute_brier_score",
    "compute_ece",
    "compute_mc_statistics",
    "compute_nll",
    "compute_risk_coverage",
    "enable_mc_dropout",
    "evaluate_trust_decision",
    "mc_dropout_predict_batch",
    "select_uncertainty_threshold_on_val",
    "summarize_uncertainty_metrics",
]

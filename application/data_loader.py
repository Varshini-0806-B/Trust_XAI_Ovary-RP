"""Load real saved training status, metrics tables, and figures for the Streamlit app."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from utils import get_project_root, load_config, load_json


def _safe_load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return load_json(path)


def _safe_load_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


def load_dashboard_artifacts(project_root: str | Path | None = None) -> dict[str, Any]:
    """Inspect real checkpoints, evaluation tables, and figures without fabrication."""
    root = Path(project_root) if project_root is not None else get_project_root()
    cfg = load_config(root / "config" / "default.yaml")
    ckpt_dir = root / cfg["paths"]["checkpoints"]
    tables_dir = root / cfg["paths"]["results_tables"]
    figs_dir = root / cfg["paths"]["results_figures"]

    model_checkpoints = {
        "Attention U-Net (Segmentation)": ckpt_dir / "attention_unet_best.pt",
        "EfficientNet-B0 (CNN Baseline)": ckpt_dir / "efficientnet_b0_best.pt",
        "ViT-S/16 (Transformer Baseline)": ckpt_dir / "vit_small_best.pt",
        "Hybrid CNN-ViT": ckpt_dir / "hybrid_cnn_vit_best.pt",
        "Seg-Guided Hybrid CNN-ViT (Proposed)": ckpt_dir / "seg_guided_hybrid_best.pt",
    }
    checkpoint_status = [
        {
            "Model": name,
            "Checkpoint": path.name,
            "Trained": path.exists(),
            "Size (MB)": round(path.stat().st_size / (1024 * 1024), 2) if path.exists() else 0.0,
        }
        for name, path in model_checkpoints.items()
    ]

    return {
        "config": cfg,
        "checkpoint_status": checkpoint_status,
        "calibration_params": _safe_load_json(ckpt_dir / "seg_guided_calibration.json"),
        "dataset_inspection": _safe_load_json(tables_dir / "mmotu_inspection_report.json"),
        "class_distribution_df": _safe_load_csv(tables_dir / "mmotu_class_distribution.csv"),
        "comparison_df": _safe_load_csv(tables_dir / "final_classification_reliability_comparison.csv"),
        "ablation_df": _safe_load_csv(tables_dir / "final_ablation_study.csv"),
        "final_eval": _safe_load_json(tables_dir / "final_complete_evaluation.json"),
        "segmentation_metrics": _safe_load_json(tables_dir / "segmentation_test_metrics.json"),
        "uncertainty_metrics": _safe_load_json(tables_dir / "uncertainty_calibration_metrics.json"),
        "xai_summary": _safe_load_json(tables_dir / "xai_explainability_summary.json"),
        "figures": {
            "four_way_metrics": figs_dir / "four_way_comparison_metrics.png",
            "four_way_roc": figs_dir / "four_way_comparison_roc.png",
            "four_way_cm": figs_dir / "four_way_confusion_matrices.png",
            "four_way_curves": figs_dir / "four_way_training_curves.png",
            "ablation": figs_dir / "final_ablation_comparison.png",
            "seg_preds": figs_dir / "segmentation_test_predictions.png",
            "seg_curves": figs_dir / "segmentation_training_curves.png",
            "cal_curves": figs_dir / "uncertainty_calibration_curves.png",
            "unc_dist": figs_dir / "uncertainty_distributions.png",
            "risk_cov": figs_dir / "uncertainty_risk_coverage.png",
            "xai_gradcam": figs_dir / "xai_gradcam_pp_grid.png",
            "xai_vit": figs_dir / "xai_vit_attention_grid.png",
            "xai_shap": figs_dir / "xai_shap_grid.png",
        },
    }

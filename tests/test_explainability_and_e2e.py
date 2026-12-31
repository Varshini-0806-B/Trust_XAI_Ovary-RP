"""Tests for Grad-CAM++, ViT Attention, SHAP, file artifacts, and application predictor."""

from __future__ import annotations

import numpy as np
import torch

from application.predictor import TrustXAIOvaryPredictor
from explainability.grad_cam_pp import (
    SegGuidedGradCAMPlusPlus,
    denormalize_image,
    overlay_heatmap,
)
from explainability.shap_explainer import SegGuidedSHAPExplainer
from explainability.vit_attention import ViTAttentionExtractor
from models.seg_guided_hybrid import build_seg_guided_hybrid_model
from uncertainty.mc_dropout import UNCERTAINTY_ELEVATED_MESSAGE, UNCERTAINTY_NORMAL_MESSAGE
from utils import get_project_root, load_config, load_json


def test_gradcam_pp_and_vit_attention_on_real_checkpoint() -> None:
    root = get_project_root()
    cfg = load_config()
    ckpt = torch.load(
        root / "checkpoints" / "seg_guided_hybrid_best.pt",
        map_location="cpu",
        weights_only=False,
    )
    model = build_seg_guided_hybrid_model(ckpt.get("config", cfg), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    torch.manual_seed(11)
    orig = torch.randn(1, 3, 224, 224)
    tumor = torch.randn(1, 3, 224, 224)

    gradcam = SegGuidedGradCAMPlusPlus(model)
    cam_out = gradcam.explain(orig, tumor)
    assert cam_out["orig_cam"].shape == (224, 224)
    assert 0.0 <= float(cam_out["orig_cam"].min()) <= float(cam_out["orig_cam"].max()) <= 1.0
    assert cam_out["tumor_cam"] is not None
    assert cam_out["tumor_cam"].shape == (224, 224)

    rgb = denormalize_image(orig.squeeze(0))
    ov = overlay_heatmap(rgb, cam_out["orig_cam"])
    assert ov.shape == (224, 224, 3)
    assert ov.dtype == np.uint8

    vit_ext = ViTAttentionExtractor(model)
    vit_out = vit_ext.explain(orig, tumor)
    assert vit_out["rollout_map"].shape == (224, 224)
    assert vit_out["num_vit_layers"] == 12
    assert vit_out["stream_weights"].shape == (3,)
    assert np.isclose(float(vit_out["stream_weights"].sum()), 1.0, atol=1e-4)


def test_shap_explainer_bounded_budget_on_real_checkpoint() -> None:
    root = get_project_root()
    cfg = load_config()
    ckpt = torch.load(
        root / "checkpoints" / "seg_guided_hybrid_best.pt",
        map_location="cpu",
        weights_only=False,
    )
    model = build_seg_guided_hybrid_model(ckpt.get("config", cfg), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    shap_exp = SegGuidedSHAPExplainer(
        model=model,
        device=torch.device("cpu"),
        class_names=list(cfg["data"]["class_names"]),
        max_evals=16,
        batch_size=8,
    )
    rgb = np.random.default_rng(42).uniform(0.0, 1.0, size=(224, 224, 3)).astype(np.float32)
    tumor = torch.randn(1, 3, 224, 224)
    res = shap_exp.explain(rgb, tumor)
    assert res["signed_shap_map"].shape == (224, 224)
    assert res["abs_shap_norm"].shape == (224, 224)
    assert 0.0 <= float(res["abs_shap_norm"].max()) <= 1.0 + 1e-5


def test_saved_artifacts_and_file_handling() -> None:
    root = get_project_root()
    required_files = [
        root / "checkpoints" / "attention_unet_best.pt",
        root / "checkpoints" / "efficientnet_b0_best.pt",
        root / "checkpoints" / "vit_small_best.pt",
        root / "checkpoints" / "hybrid_cnn_vit_best.pt",
        root / "checkpoints" / "seg_guided_hybrid_best.pt",
        root / "checkpoints" / "seg_guided_calibration.json",
        root / "results" / "tables" / "final_complete_evaluation.json",
        root / "results" / "tables" / "uncertainty_calibration_metrics.json",
        root / "results" / "tables" / "xai_explainability_summary.json",
        root / "results" / "figures" / "xai_gradcam_pp_grid.png",
        root / "results" / "figures" / "xai_vit_attention_grid.png",
        root / "results" / "figures" / "xai_shap_grid.png",
        root / "results" / "figures" / "final_ablation_comparison.png",
    ]
    for p in required_files:
        assert p.exists(), f"Expected artifact missing: {p}"

    final_eval = load_json(root / "results" / "tables" / "final_complete_evaluation.json")
    assert len(final_eval["four_way_comparison"]) == 4
    assert len(final_eval["ablation_study"]) == 6


def test_application_end_to_end_predictor() -> None:
    predictor = TrustXAIOvaryPredictor()
    synthetic_rgb = np.random.default_rng(7).integers(0, 255, size=(256, 256, 3), dtype=np.uint8)
    out = predictor.predict_from_array(synthetic_rgb, mc_samples=3, include_gradcam=True)

    assert out["pred_class_name"] in predictor.class_names
    assert 0.0 <= out["confidence"] <= 1.0
    assert out["predictive_entropy"] >= 0.0
    assert out["predictive_variance"] >= 0.0
    assert out["predicted_mask"].shape == (224, 224)
    assert out["gradcam_heatmap"].shape == (224, 224)
    assert out["gradcam_overlay"].shape == (224, 224, 3)
    assert out["trust_message"] in {UNCERTAINTY_ELEVATED_MESSAGE, UNCERTAINTY_NORMAL_MESSAGE}

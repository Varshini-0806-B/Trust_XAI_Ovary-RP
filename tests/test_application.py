"""Comprehensive tests for the Streamlit application, validation, report generation, and startup."""

from __future__ import annotations

from io import BytesIO
import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from application.data_loader import load_dashboard_artifacts
from application.predictor import TrustXAIOvaryPredictor, validate_uploaded_image
from application.report_generator import SAFETY_DISCLAIMER, build_pdf_analysis_report
from utils import get_project_root


def _make_png_bytes(width: int = 256, height: int = 256) -> bytes:
    arr = np.random.default_rng(123).integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_validate_uploaded_image_and_error_handling() -> None:
    good_bytes = _make_png_bytes(128, 128)
    arr, meta = validate_uploaded_image(good_bytes, "test_ultrasound.png")
    assert arr.shape == (128, 128, 3)
    assert meta["width"] == 128 and meta["height"] == 128

    # Unsupported extension
    try:
        validate_uploaded_image(good_bytes, "scan.bmp")
        raise AssertionError("Expected ValueError for .bmp")
    except ValueError as err:
        assert "Unsupported file type" in str(err)

    # Too small image
    tiny_bytes = _make_png_bytes(16, 16)
    try:
        validate_uploaded_image(tiny_bytes, "tiny.png")
        raise AssertionError("Expected ValueError for tiny dimensions")
    except ValueError as err:
        assert "too small" in str(err)

    # Corrupted bytes
    try:
        validate_uploaded_image(b"not-a-valid-image", "broken.jpg")
        raise AssertionError("Expected ValueError for corrupted bytes")
    except ValueError as err:
        assert "Could not decode" in str(err)


def test_dashboard_artifacts_loader() -> None:
    artifacts = load_dashboard_artifacts()
    assert len(artifacts["checkpoint_status"]) == 5
    assert all(row["Trained"] for row in artifacts["checkpoint_status"])
    assert artifacts["comparison_df"] is not None
    assert len(artifacts["comparison_df"]) == 4
    assert artifacts["segmentation_metrics"] is not None
    assert artifacts["uncertainty_metrics"] is not None


def test_predictor_full_pipeline_and_pdf_report_generation() -> None:
    predictor = TrustXAIOvaryPredictor()
    rgb_bytes = _make_png_bytes(240, 240)
    arr, meta = validate_uploaded_image(rgb_bytes, "sample_case.png")

    res = predictor.predict_from_array(
        rgb_image=arr,
        mc_samples=5,
        include_gradcam=True,
        include_vit_attention=True,
        include_shap=False,
    )
    assert res["pred_class_name"] in predictor.class_names
    assert res["binary_risk_group"] in {"Benign-Spectrum", "Malignant-Spectrum"}
    assert abs(sum(res["probabilities"].values()) - 1.0) < 1e-4
    assert "gradcam_overlay" in res and "vit_rollout_overlay" in res

    pdf_bytes = build_pdf_analysis_report("sample_case", meta, res)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 5000
    assert SAFETY_DISCLAIMER  # referenced in PDF generator


def test_streamlit_app_startup_and_navigation() -> None:
    app_path = get_project_root() / "application" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception

    # Sign in via Clinician Sign-In form
    at.button[0].click().run()
    assert not at.exception

    # Navigate through all sidebar bar buttons
    for nav_key in [
        "nav_Model Comparison",
        "nav_Explainability",
        "nav_About the Project",
        "nav_Ultrasound Analysis",
    ]:
        at.sidebar.button(key=nav_key).click().run()
        assert not at.exception

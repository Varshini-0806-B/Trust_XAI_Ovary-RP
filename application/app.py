"""Trust XAI Ovary 2.0 — Colorful Medical AI Research Dashboard with Doctor Sign-In.

Run with:
    streamlit run application/app.py
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

# Ensure project root is importable when launched via `streamlit run application/app.py`
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
import streamlit as st

from application.data_loader import load_dashboard_artifacts
from application.predictor import TrustXAIOvaryPredictor, validate_uploaded_image
from application.report_generator import SAFETY_DISCLAIMER, build_pdf_analysis_report


st.set_page_config(
    page_title="Trust XAI Ovary 2.0",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp {
        background: #ffffff;
        color: #0f172a;
      }
      section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e1b4b 55%, #0f4c5c 100%);
        color: #f8fafc;
      }
      section[data-testid="stSidebar"] h1,
      section[data-testid="stSidebar"] h2,
      section[data-testid="stSidebar"] h3,
      section[data-testid="stSidebar"] p,
      section[data-testid="stSidebar"] span,
      section[data-testid="stSidebar"] label,
      section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] {
        color: #f1f5f9 !important;
      }
      section[data-testid="stSidebar"] button[kind="secondary"] {
        background: #ffffff !important;
        color: #0f172a !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 10px !important;
        font-weight: 500 !important;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.12) !important;
      }
      section[data-testid="stSidebar"] button[kind="secondary"] p,
      section[data-testid="stSidebar"] button[kind="secondary"] span {
        color: #0f172a !important;
      }
      section[data-testid="stSidebar"] button[kind="secondary"]:hover {
        background: #f1f5f9 !important;
        border-color: #38bdf8 !important;
      }
      section[data-testid="stSidebar"] button[kind="primary"] {
        background: #e0f2fe !important;
        color: #0369a1 !important;
        border: 1px solid #38bdf8 !important;
        border-left: 5px solid #0284c7 !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        box-shadow: 0 3px 10px rgba(14, 165, 233, 0.20) !important;
      }
      section[data-testid="stSidebar"] button[kind="primary"] p,
      section[data-testid="stSidebar"] button[kind="primary"] span {
        color: #0369a1 !important;
      }
      section[data-testid="stSidebar"] .st-key-signout_btn button {
        background: #ffffff !important;
        color: #dc2626 !important;
        border: 1px solid #fecaca !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
      }
      section[data-testid="stSidebar"] .st-key-signout_btn button p,
      section[data-testid="stSidebar"] .st-key-signout_btn button span {
        color: #dc2626 !important;
      }
      .hero-card {
        background: linear-gradient(135deg, #0ea5e9 0%, #6366f1 50%, #ec4899 100%);
        color: #ffffff;
        padding: 1.4rem 1.7rem;
        border-radius: 16px;
        box-shadow: 0 10px 25px rgba(99, 102, 241, 0.22);
        margin-bottom: 1.1rem;
      }
      .hero-card h1 { color: #ffffff; margin: 0; font-size: 1.85rem; font-weight: 700; }
      .hero-card p { color: #f8fafc; margin: 0.4rem 0 0 0; font-size: 1.0rem; opacity: 0.95; }
      .kpi-card {
        border-radius: 14px;
        padding: 1rem 1.15rem;
        color: #ffffff;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.12);
        margin-bottom: 0.75rem;
      }
      .kpi-teal { background: linear-gradient(135deg, #0d9488 0%, #06b6d4 100%); }
      .kpi-indigo { background: linear-gradient(135deg, #4f46e5 0%, #8b5cf6 100%); }
      .kpi-amber { background: linear-gradient(135deg, #d97706 0%, #f59e0b 100%); }
      .kpi-rose { background: linear-gradient(135deg, #e11d48 0%, #f43f5e 100%); }
      .kpi-label { font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.04em; opacity: 0.9; }
      .kpi-value { font-size: 1.65rem; font-weight: 700; margin: 0.2rem 0; }
      .kpi-sub { font-size: 0.82rem; opacity: 0.92; }
      .disclaimer-box {
        background: linear-gradient(90deg, #fffbeb 0%, #fef3c7 100%);
        border-left: 5px solid #f59e0b;
        padding: 0.85rem 1.1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        color: #78350f;
        font-size: 0.92rem;
        box-shadow: 0 2px 8px rgba(217, 119, 6, 0.10);
      }
      .login-card {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-top: 5px solid #0284c7;
        border-radius: 14px;
        padding: 1.75rem 2rem;
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.08);
      }
      .sidebar-clinician-card {
        background: #ffffff;
        color: #0f172a !important;
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        margin-bottom: 0.9rem;
        border-left: 4px solid #0284c7;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.15);
      }
      section[data-testid="stSidebar"] .sidebar-clinician-card,
      section[data-testid="stSidebar"] .sidebar-clinician-card strong,
      section[data-testid="stSidebar"] .sidebar-clinician-card span {
        color: #0f172a !important;
      }
      .stFormSubmitButton button {
        background: linear-gradient(135deg, #0284c7 0%, #4f46e5 100%) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.55rem 1rem !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading trained Attention U-Net and Seg-Guided Hybrid CNN-ViT checkpoints...")
def get_predictor() -> TrustXAIOvaryPredictor:
    return TrustXAIOvaryPredictor(project_root=_PROJECT_ROOT)


@st.cache_data(show_spinner=False)
def get_artifacts() -> dict[str, Any]:
    return load_dashboard_artifacts(project_root=_PROJECT_ROOT)


def _render_safety_banner() -> None:
    pass


def _render_doctor_signin() -> None:
    st.markdown(
        """
        <div class="hero-card">
          <h1>🩺 Trust XAI Ovary 2.0 — Clinician Portal</h1>
          <p>Uncertainty-Aware Hybrid CNN-ViT Framework for Explainable Ovarian Tumor Diagnosis</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, center_col, _ = st.columns([0.8, 1.4, 0.8])
    with center_col:
        st.markdown(
            """
            <div class="login-card" style="margin-bottom: 1rem;">
              <h3 style="margin:0 0 0.25rem 0; color:#0f172a;">Clinician Sign-In</h3>
              <p style="margin:0; color:#475569; font-size:0.9rem;">
                Authenticate to access ovarian ultrasound segmentation, uncertainty-gated diagnosis, and XAI tools.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.form("doctor_signin_form"):
            doctor_name = st.text_input("Clinician Name", value="Dr. A. Sharma", placeholder="e.g., Dr. A. Sharma")
            specialty = st.selectbox(
                "Clinical Department",
                [
                    "Gynecologic Oncology",
                    "Radiology & Ultrasound",
                    "Pathology & Diagnostics",
                    "Clinical AI Research",
                ],
            )
            access_code = st.text_input(
                "Portal Access Code",
                value="OVARY-XAI",
                type="password",
                help="Research portal code: OVARY-XAI",
            )
            submitted = st.form_submit_button("Sign In", use_container_width=True)

        if submitted:
            if not doctor_name.strip():
                st.error("Please enter your clinician name.")
            elif access_code.strip() != "OVARY-XAI":
                st.error("Invalid portal access code. Use `OVARY-XAI`.")
            else:
                st.session_state["doctor_auth"] = {
                    "name": doctor_name.strip(),
                    "specialty": specialty,
                }
                st.rerun()


def _render_kpi_card(css_class: str, label: str, value: str, sub: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card {css_class}">
          <div class="kpi-label">{label}</div>
          <div class="kpi-value">{value}</div>
          <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_dashboard(artifacts: dict[str, Any]) -> None:
    doc = st.session_state["doctor_auth"]
    st.markdown(
        f"""
        <div class="hero-card">
          <h1>Trust XAI Ovary 2.0</h1>
          <p>Welcome, <strong>{doc['name']}</strong> ({doc['specialty']}) — Uncertainty-Aware Hybrid CNN-ViT Dashboard</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_safety_banner()

    comp_df = artifacts.get("comparison_df")
    seg = artifacts.get("segmentation_metrics")
    unc = artifacts.get("uncertainty_metrics")
    insp = artifacts.get("dataset_inspection")

    # Colorful KPI Strip
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        total_imgs = insp.get("total_images_all_subsets", 1639) if insp else "N/A"
        _render_kpi_card("kpi-teal", "MMOTU Dataset", f"{total_imgs} Scans", "OTU_2d: 1,469 imgs | 8 Classes")
    with k2:
        if seg:
            _render_kpi_card("kpi-indigo", "Attention U-Net Dice", f"{seg['dice']:.4f}", f"IoU: {seg['iou']:.4f} | Spec: {seg['specificity']:.4f}")
        else:
            _render_kpi_card("kpi-indigo", "Attention U-Net Dice", "N/A", "Not evaluated yet")
    with k3:
        if comp_df is not None and not comp_df.empty:
            best_row = comp_df.loc[comp_df["accuracy"].idxmax()]
            _render_kpi_card("kpi-amber", "Best Full-Set Acc", f"{best_row['accuracy']:.2%}", f"{best_row['model']} (F1 {best_row['f1_macro']:.3f})")
        else:
            _render_kpi_card("kpi-amber", "Best Full-Set Acc", "N/A", "Comparison table missing")
    with k4:
        if unc:
            trust = unc["test"]["trust_mechanism"]
            _render_kpi_card("kpi-rose", "Trust-Gated Acc", f"{trust['test_accepted_accuracy']:.2%}", f"Coverage: {trust['test_coverage']:.1%} (H <= {unc['entropy_threshold']:.3f})")
        else:
            _render_kpi_card("kpi-rose", "Trust-Gated Acc", "N/A", "Uncertainty metrics missing")

    col_ckpt, col_chart = st.columns([1.15, 1.0])
    with col_ckpt:
        st.subheader("Trained Checkpoints Status")
        ckpt_df = pd.DataFrame(artifacts["checkpoint_status"])
        if bool(ckpt_df["Trained"].all()):
            st.success("All 5 trained model checkpoints are verified on disk.")
        else:
            st.warning("Some model checkpoints are missing.")
        st.dataframe(ckpt_df, use_container_width=True, hide_index=True)

    with col_chart:
        st.subheader("Model Accuracy vs. Macro-AUC (Test Set)")
        if comp_df is not None and not comp_df.empty:
            chart_df = comp_df.set_index("model")[["accuracy", "f1_macro", "roc_auc_macro"]]
            st.bar_chart(chart_df, color=["#0ea5e9", "#8b5cf6", "#ec4899"])

    if comp_df is not None:
        st.subheader("Classification & Reliability Summary (n = 221 Test Set)")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)


def _render_ultrasound_analysis(artifacts: dict[str, Any]) -> None:
    st.title("Ultrasound Image Analysis")
    _render_safety_banner()

    ckpt_df = pd.DataFrame(artifacts["checkpoint_status"])
    seg_ok = bool(ckpt_df.loc[ckpt_df["Checkpoint"] == "attention_unet_best.pt", "Trained"].iloc[0])
    cls_ok = bool(ckpt_df.loc[ckpt_df["Checkpoint"] == "seg_guided_hybrid_best.pt", "Trained"].iloc[0])
    if not (seg_ok and cls_ok):
        st.error("Required trained checkpoints (`attention_unet_best.pt` and `seg_guided_hybrid_best.pt`) are missing.")
        return

    with st.expander("Inference & Explainability Controls", expanded=True):
        c1, c2, c3 = st.columns([1.4, 1.0, 1.0])
        with c1:
            uploaded = st.file_uploader(
                "Upload Ovarian Ultrasound Image (PNG, JPG, JPEG — not saved to disk)",
                type=["png", "jpg", "jpeg"],
            )
        with c2:
            mc_samples = st.slider("MC Dropout Passes (T)", min_value=5, max_value=30, value=20, step=5)
        with c3:
            enable_shap = st.checkbox("Run SHAP PartitionExplainer (slower on CPU)", value=False)
            shap_evals = st.slider("SHAP Max Evals", min_value=16, max_value=96, value=48, step=16, disabled=not enable_shap)

    if uploaded is None:
        st.info("Upload a PNG, JPG, or JPEG ultrasound image above to run real-time segmentation, classification, uncertainty estimation, and XAI.")
        return

    try:
        rgb_arr, img_meta = validate_uploaded_image(uploaded.getvalue(), uploaded.name)
    except ValueError as err:
        st.error(f"Invalid image upload: {err}")
        return

    st.caption(f"Validated image: `{img_meta['filename']}` ({img_meta['width']} × {img_meta['height']} px). Processed in memory only.")

    with st.spinner("Running Attention U-Net segmentation, MC Dropout classification, and XAI..."):
        predictor = get_predictor()
        res = predictor.predict_from_array(
            rgb_image=rgb_arr,
            mc_samples=mc_samples,
            include_gradcam=True,
            include_vit_attention=True,
            include_shap=enable_shap,
            shap_max_evals=shap_evals,
        )

    st.subheader("1. Classification & Uncertainty Assessment")
    if res["uncertainty_flagged"]:
        st.error(f"**Reliability Alert:** {res['trust_message']}")
    else:
        st.success(f"**Reliability Status:** {res['trust_message']}")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        _render_kpi_card("kpi-indigo", "Predicted Class", res["pred_class_name"], res["binary_risk_group"])
    with m2:
        _render_kpi_card("kpi-rose", "Malignant-Spectrum Prob", f"{res['malignant_spectrum_prob']:.1%}", f"Benign: {res['benign_spectrum_prob']:.1%}")
    with m3:
        _render_kpi_card("kpi-teal", "Calibrated Confidence", f"{res['confidence']:.2%}", f"Temp T={res['temperature']:.4f}")
    with m4:
        _render_kpi_card("kpi-amber", "Predictive Entropy", f"{res['predictive_entropy']:.4f}", f"Threshold: {res['entropy_threshold']:.4f}")

    st.caption(
        f"MC Dropout (`T={res['mc_samples']}`), Predictive Variance: `{res['predictive_variance']:.6f}`, "
        f"Mutual Information: `{res['mutual_information']:.4f}`. "
        "Note: Statistical model confidence is NOT a clinical certainty or standalone probability of disease."
    )

    prob_df = pd.DataFrame(
        [
            {
                "Class": cls,
                "Calibrated Probability": res["probabilities"][cls],
                "Uncalibrated Probability": res["uncalibrated_probabilities"][cls],
            }
            for cls in predictor.class_names
        ]
    ).sort_values("Calibrated Probability", ascending=False)
    col_chart, col_tbl = st.columns([1.2, 1.0])
    with col_chart:
        st.bar_chart(prob_df.set_index("Class")["Calibrated Probability"], color="#6366f1")
    with col_tbl:
        st.dataframe(prob_df, use_container_width=True, hide_index=True)

    st.subheader("2. Attention U-Net Tumor Segmentation (Predicted Mask Only)")
    s1, s2, s3 = st.columns(3)
    s1.image(res["orig_rgb_224"], caption="Preprocessed Ultrasound (224×224)", use_container_width=True)
    s2.image((res["predicted_mask"] * 255).astype(np.uint8), caption=f"Predicted Mask (FG ratio: {res['tumor_fg_ratio']:.2%})", use_container_width=True)
    s3.image(res["boundary_overlay"], caption="Tumor Boundary Overlay", use_container_width=True)

    st.subheader("3. Explainable AI (XAI) Visualizations")
    x_cols = st.columns(4 if enable_shap else 3)
    x_cols[0].image(res["gradcam_overlay"], caption="Grad-CAM++ Overlay (Orig CNN)", use_container_width=True)
    x_cols[1].image(res["vit_rollout_overlay"], caption="ViT Attention Rollout (12 Layers)", use_container_width=True)
    if "vit_to_tumor_overlay" in res:
        x_cols[2].image(res["vit_to_tumor_overlay"], caption="ViT->Tumor Cross-Attention", use_container_width=True)
    else:
        x_cols[2].image(res["gradcam_heatmap"], caption="Grad-CAM++ Heatmap", use_container_width=True)
    if enable_shap and "shap_abs_overlay" in res:
        x_cols[3].image(res["shap_abs_overlay"], caption=f"SHAP Overlay (max_evals={res['shap_max_evals']})", use_container_width=True)

    with st.expander("What do these visualizations mean?"):
        st.markdown(
            "- **Tumor Segmentation:** Shows where the Attention U-Net located the suspected lesion boundary.\n"
            "- **Grad-CAM++ Overlay:** Highlights local ultrasound regions that strongly influenced the EfficientNet-B0 CNN features.\n"
            "- **ViT Attention Rollout & Cross-Attention:** Shows global anatomical context attended by the Vision Transformer and how the transformer attends to tumor-focused CNN tokens.\n"
            "- **SHAP Overlay (Optional):** Estimates which image regions increased or decreased the predicted class probability under blur perturbation."
        )

    st.subheader("4. Download Research Analysis Report (PDF)")
    image_id = Path(img_meta["filename"]).stem
    pdf_bytes = build_pdf_analysis_report(image_identifier=image_id, image_meta=img_meta, result=res)
    st.download_button(
        label="Download PDF Research Report",
        data=pdf_bytes,
        file_name=f"trust_xai_ovary_report_{image_id}.pdf",
        mime="application/pdf",
    )


def _render_model_comparison(artifacts: dict[str, Any]) -> None:
    st.title("Model Comparison & Ablation Studies")
    _render_safety_banner()

    comp_df = artifacts.get("comparison_df")
    ablation_df = artifacts.get("ablation_df")
    seg = artifacts.get("segmentation_metrics")

    st.subheader("4-Way Classification & Reliability Comparison (Test Set, n=221)")
    if comp_df is not None:
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.subheader("Segmentation Performance (Attention U-Net, Separate Evaluation)")
    if seg:
        seg_df = pd.DataFrame(
            [
                {
                    "Model": "Attention U-Net (Epoch 48)",
                    "Test Samples": seg["test_samples"],
                    "Mean Dice": round(seg["dice"], 4),
                    "Mean IoU": round(seg["iou"], 4),
                    "Precision": round(seg["precision"], 4),
                    "Recall": round(seg["recall"], 4),
                    "Specificity": round(seg["specificity"], 4),
                    "Global Dice": round(seg["global_dice"], 4),
                }
            ]
        )
        st.dataframe(seg_df, use_container_width=True, hide_index=True)

    st.subheader("Ablation Study (CNN -> ViT -> Hybrid -> Seg-Guided -> Uncertainty)")
    if ablation_df is not None:
        st.dataframe(ablation_df, use_container_width=True, hide_index=True)

    figs = artifacts["figures"]
    tab1, tab2, tab3, tab4 = st.tabs(["Metrics & Ablation", "ROC Curves", "Confusion Matrices", "Training & Calibration"])
    with tab1:
        if figs["four_way_metrics"].exists():
            st.image(str(figs["four_way_metrics"]), caption="4-Way Classification Metrics", use_container_width=True)
        if figs["ablation"].exists():
            st.image(str(figs["ablation"]), caption="Ablation Study: Accuracy vs Calibration", use_container_width=True)
    with tab2:
        if figs["four_way_roc"].exists():
            st.image(str(figs["four_way_roc"]), caption="4-Way Macro/Micro ROC Curves", use_container_width=True)
    with tab3:
        if figs["four_way_cm"].exists():
            st.image(str(figs["four_way_cm"]), caption="4-Way Test Confusion Matrices", use_container_width=True)
    with tab4:
        if figs["four_way_curves"].exists():
            st.image(str(figs["four_way_curves"]), caption="Training & Validation Curves", use_container_width=True)
        if figs["cal_curves"].exists():
            st.image(str(figs["cal_curves"]), caption="Validation & Test Reliability Diagrams", use_container_width=True)
        if figs["risk_cov"].exists():
            st.image(str(figs["risk_cov"]), caption="Test Risk-Coverage & Selective Accuracy", use_container_width=True)


def _render_explainability_page(artifacts: dict[str, Any]) -> None:
    st.title("Explainable AI (XAI) Gallery & Methodology")
    _render_safety_banner()

    st.write(
        "Real test-set explanations generated from the trained **Segmentation-Guided Hybrid CNN-ViT** "
        "checkpoint (`seg_guided_hybrid_best.pt`) across diverse ovarian tumor categories."
    )

    xai_sum = artifacts.get("xai_summary")
    if xai_sum:
        st.dataframe(pd.DataFrame(xai_sum["samples"]), use_container_width=True, hide_index=True)

    figs = artifacts["figures"]
    if figs["xai_gradcam"].exists():
        st.subheader("Grad-CAM++ Spatial Attribution")
        st.image(str(figs["xai_gradcam"]), use_container_width=True)

    if figs["xai_vit"].exists():
        st.subheader("Vision Transformer Attention Rollout & Cross-Attention")
        st.image(str(figs["xai_vit"]), use_container_width=True)

    if figs["xai_shap"].exists():
        st.subheader("SHAP PartitionExplainer Attribution")
        st.image(str(figs["xai_shap"]), use_container_width=True)


def _render_about_page(artifacts: dict[str, Any]) -> None:
    st.title("About Trust XAI Ovary 2.0")
    _render_safety_banner()

    cfg = artifacts["config"]
    st.markdown(
        f"""
        ### Project Summary
        - **Title:** {cfg['project']['title']}
        - **Dataset:** MMOTU (`OTU_2d`, 8 ovarian tumor classes, 224×224 RGB)
        - **Segmentation Backbone:** Attention U-Net (Dice + BCE loss)
        - **Classification Backbones:** `EfficientNet-B0`, `ViT-S/16`, `Hybrid CNN-ViT`, and proposed `Seg-Guided Hybrid CNN-ViT`
        - **Uncertainty & Trust:** Monte Carlo Dropout (`T=20`), validation-fitted Temperature Scaling, and validation-selected predictive-entropy abstention gate
        - **Explainability:** Grad-CAM++, ViT 12-layer Attention Rollout + Cross-Attention, and SHAP `PartitionExplainer`

        ### Privacy & Clinical Safety
        - Uploaded ultrasound images are processed **strictly in memory** and are **not saved** to disk by default.
        - No personally identifiable patient information (PII) is requested or stored.
        - {SAFETY_DISCLAIMER}
        """
    )


def main() -> None:
    if "doctor_auth" not in st.session_state:
        with st.sidebar:
            st.markdown("## 🩺 Trust XAI Ovary 2.0")
            st.markdown(
                """
                <div class="sidebar-clinician-card">
                  <strong>Clinician Portal</strong><br/>
                  <span style="font-size:0.82rem;">Please sign in on the main panel to continue.</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        _render_doctor_signin()
        return

    artifacts = get_artifacts()
    doc = st.session_state["doctor_auth"]

    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Dashboard"

    nav_items = [
        ("Dashboard", "📊 Dashboard"),
        ("Ultrasound Analysis", "🩻 Ultrasound Analysis"),
        ("Model Comparison", "📈 Model Comparison"),
        ("Explainability", "🧠 Explainability"),
        ("About the Project", "ℹ️ About the Project"),
    ]

    with st.sidebar:
        st.markdown("## 🩺 Trust XAI Ovary 2.0")
        st.markdown(
            f'<div class="sidebar-clinician-card"><strong>{doc["name"]}</strong><br/>'
            f'<span style="font-size:0.82rem;">{doc["specialty"]}</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown("**Navigation**")
        for key, label in nav_items:
            btn_type = "primary" if st.session_state["active_page"] == key else "secondary"
            if st.button(label, key=f"nav_{key}", type=btn_type, use_container_width=True):
                st.session_state["active_page"] = key
                st.rerun()

        st.divider()
        if st.button("Sign Out", key="signout_btn", use_container_width=True):
            del st.session_state["doctor_auth"]
            st.rerun()

    page = st.session_state["active_page"]

    if page == "Dashboard":
        _render_dashboard(artifacts)
    elif page == "Ultrasound Analysis":
        _render_ultrasound_analysis(artifacts)
    elif page == "Model Comparison":
        _render_model_comparison(artifacts)
    elif page == "Explainability":
        _render_explainability_page(artifacts)
    else:
        _render_about_page(artifacts)


if __name__ == "__main__":
    main()

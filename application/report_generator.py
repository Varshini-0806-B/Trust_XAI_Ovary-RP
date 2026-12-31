"""Generate downloadable, privacy-preserving PDF research analysis reports."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np

SAFETY_DISCLAIMER = (
    "This application is a research prototype intended for educational and research purposes. "
    "It is not a clinically validated diagnostic system and does not replace professional "
    "medical evaluation."
)


def build_pdf_analysis_report(
    image_identifier: str,
    image_meta: dict[str, Any],
    result: dict[str, Any],
) -> bytes:
    """Build a standalone PDF research analysis report for an analyzed ultrasound image (no PII)."""
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    buf = BytesIO()

    with PdfPages(buf) as pdf:
        # Page 1: Header, Safety Notice, Prediction & Uncertainty Summary, Class Probabilities
        fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
        fig.patch.set_facecolor("white")

        y = 0.95
        fig.text(0.06, y, "Trust XAI Ovary 2.0 — Research Analysis Report", fontsize=16, fontweight="bold", color="#0f4c5c")
        y -= 0.03
        fig.text(
            0.06, y,
            f"Image ID: {image_identifier} ({image_meta['width']}x{image_meta['height']} px)   |   Generated: {timestamp_utc}",
            fontsize=9.5, color="#334155",
        )
        y -= 0.022
        fig.text(
            0.06, y,
            f"Models: {result['model_info']['seg_checkpoint']} + {result['model_info']['cls_checkpoint']}   |   "
            f"Temp: {result['temperature']:.4f}   |   MC Passes: {result['mc_samples']}",
            fontsize=8.5, color="#475569",
        )

        # Safety Disclaimer Box
        y -= 0.055
        fig.text(
            0.06, y,
            f"SAFETY NOTICE: {SAFETY_DISCLAIMER}",
            fontsize=8.5, color="#78350f", wrap=True,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#fffbeb", edgecolor="#d97706", linewidth=1.2),
        )

        # Prediction & Uncertainty Summary
        y -= 0.07
        fig.text(0.06, y, "1. Prediction & Uncertainty Assessment", fontsize=12, fontweight="bold", color="#0f4c5c")
        y -= 0.025
        summary_lines = [
            f"Predicted Category (8-Class MMOTU): {result['pred_class_name']}",
            f"Research Risk Grouping: {result['binary_risk_group']} "
            f"(Benign-spectrum: {result['benign_spectrum_prob']:.2%}, Malignant-spectrum: {result['malignant_spectrum_prob']:.2%})",
            f"Calibrated Confidence (Max Softmax Prob): {result['confidence']:.4f} ({result['confidence']*100:.2f}%)",
            f"Predictive Entropy: {result['predictive_entropy']:.4f} (Validation Threshold: {result['entropy_threshold']:.4f})",
            f"Predictive Variance (MC Dropout): {result['predictive_variance']:.6f}   |   Mutual Info: {result['mutual_information']:.4f}",
            f"Reliability Status: {result['trust_message']}",
        ]
        for line in summary_lines:
            fig.text(0.07, y, f"• {line}", fontsize=9.5, color="#0f172a")
            y -= 0.024

        # Class Probability Table / Bar Chart
        y -= 0.025
        fig.text(0.06, y, "2. Calibrated Class Probability Distribution", fontsize=12, fontweight="bold", color="#0f4c5c")

        sorted_probs = sorted(result["probabilities"].items(), key=lambda kv: kv[1], reverse=True)
        classes = [k for k, _ in sorted_probs][::-1]
        vals = [v for _, v in sorted_probs][::-1]

        ax_bar = fig.add_axes([0.33, 0.34, 0.60, 0.25])
        ax_bar.barh(classes, vals, color="#0f4c5c", alpha=0.88)
        ax_bar.set_xlim(0.0, 1.0)
        ax_bar.set_xlabel("Calibrated Probability", fontsize=9)
        ax_bar.tick_params(axis="both", labelsize=8.5)
        ax_bar.grid(True, axis="x", alpha=0.3)
        for i, v in enumerate(vals):
            ax_bar.text(min(v + 0.015, 0.92), i, f"{v:.3f}", va="center", fontsize=8)

        # Page 1 bottom: Visual Panels (Original, Segmentation, Grad-CAM++, ViT Rollout, optional SHAP)
        fig.text(0.06, 0.285, "3. Segmentation & Explainability Visualizations", fontsize=12, fontweight="bold", color="#0f4c5c")

        panels: list[tuple[str, np.ndarray]] = [
            ("Original (224x224)", result["orig_rgb_224"]),
            ("Tumor Boundary", result["boundary_overlay"]),
        ]
        if "gradcam_overlay" in result:
            panels.append(("Grad-CAM++ Overlay", result["gradcam_overlay"]))
        if "vit_rollout_overlay" in result:
            panels.append(("ViT Attention Rollout", result["vit_rollout_overlay"]))
        if "shap_abs_overlay" in result:
            panels.append(("SHAP Overlay", result["shap_abs_overlay"]))

        n_panels = len(panels)
        panel_w = 0.88 / n_panels
        for idx, (title, img_arr) in enumerate(panels):
            ax_img = fig.add_axes([0.06 + idx * panel_w, 0.06, panel_w - 0.015, 0.20])
            ax_img.imshow(img_arr)
            ax_img.set_title(title, fontsize=8.5)
            ax_img.axis("off")

        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    return buf.getvalue()

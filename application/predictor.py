"""End-to-end clinical research inference pipeline for Trust XAI Ovary 2.0.

Combines:
1. Uploaded image validation (PNG/JPG/JPEG, dimensions, RGB decoding in memory).
2. Attention U-Net tumor segmentation mask prediction & boundary overlay.
3. Tumor-focused representation + original image preprocessing.
4. Segmentation-Guided Hybrid CNN-ViT MC Dropout inference with validation-fitted
   temperature scaling and entropy trust flagging.
5. Grad-CAM++, ViT Attention Rollout / Cross-Attention, and optional SHAP.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch

from explainability.grad_cam_pp import (
    SegGuidedGradCAMPlusPlus,
    denormalize_image,
    overlay_heatmap,
)
from explainability.shap_explainer import SegGuidedSHAPExplainer
from explainability.vit_attention import ViTAttentionExtractor
from models.attention_unet import AttentionUNet
from models.seg_guided_hybrid import build_seg_guided_hybrid_model
from preprocessing.transforms import build_transforms, preprocess_image
from preprocessing.tumor_focus import build_tumor_focused_tensor, predict_tumor_mask_tensor
from uncertainty.calibration import evaluate_trust_decision
from uncertainty.mc_dropout import compute_mc_statistics, mc_dropout_predict_batch
from utils import get_project_root, inspect_device, load_config, load_json

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}

# Research mapping of the 8 MMOTU histological classes into Benign-spectrum vs. Malignant-spectrum.
MALIGNANT_SPECTRUM_CLASSES = {"High_Grade_Serous_Cystadenoma"}


def validate_uploaded_image(
    file_bytes: bytes,
    filename: str,
    min_size: int = 32,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Validate uploaded image format and dimensions in memory (never writes to disk)."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Allowed formats: PNG, JPG, JPEG."
        )
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    try:
        with Image.open(BytesIO(file_bytes)) as pil_img:
            pil_img.load()
            rgb_img = pil_img.convert("RGB")
            arr = np.asarray(rgb_img, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Could not decode image '{filename}': {exc}") from exc

    h, w = arr.shape[:2]
    if h < min_size or w < min_size:
        raise ValueError(
            f"Image dimensions ({w}x{h}) are too small; minimum required is {min_size}x{min_size}."
        )

    meta = {
        "filename": Path(filename).name,
        "width": int(w),
        "height": int(h),
        "channels": int(arr.shape[2]) if arr.ndim == 3 else 1,
    }
    return arr, meta


def create_mask_boundary_overlay(
    rgb_01: np.ndarray,
    binary_mask: np.ndarray,
) -> np.ndarray:
    """Render semi-transparent tumor fill and crisp contour boundary onto `[0, 1]` RGB."""
    rgb_u8 = np.clip(rgb_01 * 255.0, 0, 255).astype(np.uint8)
    mask_u8 = (binary_mask > 0.5).astype(np.uint8)

    overlay = rgb_u8.copy()
    if mask_u8.any():
        tint = np.zeros_like(rgb_u8)
        tint[..., 1] = 220  # Teal/green highlight
        tint[..., 2] = 180
        fg = mask_u8.astype(bool)
        overlay[fg] = (0.65 * rgb_u8[fg] + 0.35 * tint[fg]).astype(np.uint8)
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 180), 2)
    return overlay


class TrustXAIOvaryPredictor:
    """Reusable inference wrapper loading real trained checkpoints."""

    def __init__(self, project_root: str | Path | None = None) -> None:
        self.root = Path(project_root) if project_root is not None else get_project_root()
        self.cfg = load_config(self.root / "config" / "default.yaml")
        device_info = inspect_device(
            preferred=str(self.cfg["device"]["preferred"]),
            cpu_threads=self.cfg["device"].get("cpu_threads"),
        )
        self.device = device_info.device
        self.class_names: list[str] = list(self.cfg["data"]["class_names"])

        seg_ckpt_path = self.root / self.cfg["paths"]["checkpoints"] / "attention_unet_best.pt"
        cls_ckpt_path = self.root / self.cfg["paths"]["checkpoints"] / "seg_guided_hybrid_best.pt"
        if not seg_ckpt_path.exists():
            raise FileNotFoundError(f"Segmentation checkpoint not found: {seg_ckpt_path}")
        if not cls_ckpt_path.exists():
            raise FileNotFoundError(f"Classification checkpoint not found: {cls_ckpt_path}")

        seg_ckpt = torch.load(seg_ckpt_path, map_location=self.device, weights_only=False)
        self.seg_epoch = seg_ckpt.get("epoch")
        self.seg_model = AttentionUNet(
            in_channels=int(self.cfg["data"]["num_channels"]),
            out_channels=1,
        ).to(self.device)
        self.seg_model.load_state_dict(seg_ckpt["model_state_dict"])
        self.seg_model.eval()

        cls_ckpt = torch.load(cls_ckpt_path, map_location=self.device, weights_only=False)
        self.cls_epoch = cls_ckpt.get("epoch")
        cls_cfg = cls_ckpt.get("config", self.cfg)
        self.cls_model = build_seg_guided_hybrid_model(cls_cfg, pretrained=False).to(self.device)
        self.cls_model.load_state_dict(cls_ckpt["model_state_dict"])
        self.cls_model.eval()

        calib_path = self.root / self.cfg["paths"]["checkpoints"] / "seg_guided_calibration.json"
        if calib_path.exists():
            calib = load_json(calib_path)
            self.calibration_available = True
            self.temperature = float(calib["fitted_temperature"])
            self.entropy_threshold = float(calib["entropy_threshold"])
        else:
            self.calibration_available = False
            self.temperature = 1.0
            self.entropy_threshold = float(self.cfg["uncertainty"]["predictive_entropy_threshold"])

        self.test_transform = build_transforms(self.cfg["data"], split="test")
        self.gradcam = SegGuidedGradCAMPlusPlus(self.cls_model)
        self.vit_attn = ViTAttentionExtractor(self.cls_model)

    def predict_from_array(
        self,
        rgb_image: np.ndarray,
        mc_samples: int = 20,
        include_gradcam: bool = True,
        include_vit_attention: bool = True,
        include_shap: bool = False,
        shap_max_evals: int = 48,
    ) -> dict[str, Any]:
        """Run segmentation -> tumor-focus -> MC Dropout -> trust gate -> XAI."""
        prep_cfg = self.cfg["data"]["preprocessing"]
        mean = tuple(float(x) for x in prep_cfg["normalize_mean"])
        std = tuple(float(x) for x in prep_cfg["normalize_std"])

        img_prep = preprocess_image(rgb_image, self.cfg["data"])
        orig_tensor = self.test_transform(image=img_prep)["image"].unsqueeze(0).to(self.device)
        orig_rgb_224 = denormalize_image(orig_tensor.squeeze(0), mean=mean, std=std)

        prob_mask = predict_tumor_mask_tensor(self.seg_model, orig_tensor)
        seg_mask = (prob_mask >= 0.5).float()
        mask_np = seg_mask[0].cpu().numpy()
        boundary_overlay = create_mask_boundary_overlay(orig_rgb_224, mask_np)

        tumor_focus_cfg = self.cfg.get("tumor_focus", {})
        tumor_single, tumor_meta = build_tumor_focused_tensor(
            image_norm=orig_tensor.squeeze(0),
            prob_mask=prob_mask.squeeze(0),
            mean=mean,
            std=std,
            bg_alpha=float(tumor_focus_cfg.get("bg_alpha", 0.30)),
            prob_threshold=float(tumor_focus_cfg.get("prob_threshold", 0.50)),
            context_margin=float(tumor_focus_cfg.get("context_margin", 0.20)),
            dilate_kernel=int(tumor_focus_cfg.get("dilate_kernel", 9)),
        )
        tumor_tensor = tumor_single.unsqueeze(0).to(self.device)

        mc_out = mc_dropout_predict_batch(
            model=self.cls_model,
            orig_images=orig_tensor,
            tumor_images=tumor_tensor,
            num_samples=mc_samples,
            temperature=self.temperature,
            use_backbone_cache=True,
        )
        uncal_stats = compute_mc_statistics(mc_out["logits_samples"], temperature=1.0)

        cal_probs = mc_out["mean_probs"][0].cpu().numpy()
        uncal_probs = uncal_stats["mean_probs"][0].cpu().numpy()
        pred_idx = int(mc_out["pred_class"][0].item())
        pred_name = self.class_names[pred_idx]
        confidence = float(mc_out["confidence"][0].item())
        entropy = float(mc_out["predictive_entropy"][0].item())
        variance = float(mc_out["predictive_variance"][0].item())
        mutual_info = float(mc_out["mutual_information"][0].item())
        flagged, trust_message = evaluate_trust_decision(entropy, self.entropy_threshold)

        malignant_prob = float(
            sum(
                cal_probs[i]
                for i, cname in enumerate(self.class_names)
                if cname in MALIGNANT_SPECTRUM_CLASSES
            )
        )
        benign_prob = float(max(0.0, 1.0 - malignant_prob))
        binary_group = (
            "Malignant-Spectrum"
            if pred_name in MALIGNANT_SPECTRUM_CLASSES
            else "Benign-Spectrum"
        )

        result: dict[str, Any] = {
            "orig_rgb_224": (np.clip(orig_rgb_224 * 255.0, 0, 255)).astype(np.uint8),
            "predicted_mask": mask_np,
            "boundary_overlay": boundary_overlay,
            "tumor_fg_ratio": float(tumor_meta.get("pred_fg_ratio", float(mask_np.mean()))),
            "pred_class_id": pred_idx,
            "pred_class_name": pred_name,
            "binary_risk_group": binary_group,
            "malignant_spectrum_prob": malignant_prob,
            "benign_spectrum_prob": benign_prob,
            "confidence": confidence,
            "predictive_entropy": entropy,
            "predictive_variance": variance,
            "mutual_information": mutual_info,
            "entropy_threshold": self.entropy_threshold,
            "temperature": self.temperature,
            "calibration_available": self.calibration_available,
            "mc_samples": int(mc_samples),
            "uncertainty_flagged": flagged,
            "trust_message": trust_message,
            "probabilities": {
                name: float(cal_probs[i]) for i, name in enumerate(self.class_names)
            },
            "uncalibrated_probabilities": {
                name: float(uncal_probs[i]) for i, name in enumerate(self.class_names)
            },
            "model_info": {
                "seg_checkpoint": f"attention_unet_best.pt (epoch {self.seg_epoch})",
                "cls_checkpoint": f"seg_guided_hybrid_best.pt (epoch {self.cls_epoch})",
                "device": str(self.device),
            },
        }

        if include_gradcam:
            cam_res = self.gradcam.explain(orig_tensor, tumor_tensor, target_class=pred_idx)
            result["gradcam_heatmap"] = cam_res["orig_cam"]
            result["gradcam_tumor_heatmap"] = cam_res["tumor_cam"]
            result["gradcam_overlay"] = overlay_heatmap(orig_rgb_224, cam_res["orig_cam"], alpha=0.45)

        if include_vit_attention:
            vit_res = self.vit_attn.explain(orig_tensor, tumor_tensor)
            result["vit_rollout_map"] = vit_res["rollout_map"]
            result["vit_rollout_overlay"] = overlay_heatmap(orig_rgb_224, vit_res["rollout_map"], alpha=0.45)
            if vit_res["vit_to_tumor_map"] is not None:
                result["vit_to_tumor_overlay"] = overlay_heatmap(
                    orig_rgb_224, vit_res["vit_to_tumor_map"], alpha=0.45
                )
            result["stream_weights"] = vit_res["stream_weights"].tolist()

        if include_shap:
            shap_exp = SegGuidedSHAPExplainer(
                model=self.cls_model,
                device=self.device,
                class_names=self.class_names,
                mean=mean,
                std=std,
                max_evals=int(shap_max_evals),
                batch_size=16,
            )
            shap_res = shap_exp.explain(orig_rgb_224, tumor_tensor, target_class=pred_idx)
            result["shap_signed_map"] = shap_res["signed_shap_map"]
            result["shap_abs_overlay"] = overlay_heatmap(
                orig_rgb_224, shap_res["abs_shap_norm"], alpha=0.45
            )
            result["shap_max_evals"] = int(shap_max_evals)

        return result

"""Grad-CAM++ implementation for the Segmentation-Guided Hybrid CNN-ViT model.

Because `SegGuidedHybridCNNViT` applies a shared `cnn_backbone` to both the
original ultrasound image (`I_orig`) and the tumor-focused image (`I_tumor`),
this module captures activations and gradients from both forward calls of
`cnn_backbone.conv_head` and computes exact Grad-CAM++ attribution maps for
each stream.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def denormalize_image(
    tensor: torch.Tensor,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Convert a normalized `(3, H, W)` tensor into a `[0, 1]` RGB float array."""
    img = tensor.detach().cpu().float().clone()
    mean_t = torch.tensor(mean, dtype=img.dtype).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=img.dtype).view(3, 1, 1)
    img = img * std_t + mean_t
    img = torch.clamp(img, 0.0, 1.0)
    return img.permute(1, 2, 0).numpy()


def overlay_heatmap(
    rgb_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Overlay a `[0, 1]` heatmap onto a `[0, 1]` RGB image, returning uint8 RGB."""
    rgb_u8 = np.clip(rgb_image * 255.0, 0, 255).astype(np.uint8)
    hm_u8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(hm_u8, colormap)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(rgb_u8, 1.0 - alpha, colored_rgb, alpha, 0.0)
    return blended


def _compute_gradcam_pp_from_act_grad(
    activations: torch.Tensor,
    gradients: torch.Tensor,
    target_size: tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Compute normalized `[0, 1]` Grad-CAM++ map from `(1, C, H, W)` tensors."""
    # Chattopadhay et al. (2018) Grad-CAM++ closed-form pixel weights
    grads_power_2 = gradients.pow(2)
    grads_power_3 = gradients.pow(3)
    sum_act_grads3 = (activations * grads_power_3).sum(dim=(2, 3), keepdim=True)
    denom = 2.0 * grads_power_2 + sum_act_grads3 + 1e-8
    alpha = torch.where(gradients != 0.0, grads_power_2 / denom, torch.zeros_like(gradients))

    positive_grads = F.relu(gradients)
    weights = (alpha * positive_grads).sum(dim=(2, 3), keepdim=True)
    cam = (weights * activations).sum(dim=1, keepdim=True)
    cam = F.relu(cam)

    cam_up = F.interpolate(cam, size=target_size, mode="bilinear", align_corners=False)
    cam_np = cam_up.squeeze().detach().cpu().numpy()
    max_val = float(cam_np.max())
    min_val = float(cam_np.min())
    if max_val - min_val > 1e-8:
        cam_np = (cam_np - min_val) / (max_val - min_val)
    else:
        cam_np = np.zeros(target_size, dtype=np.float32)
    return cam_np.astype(np.float32)


class SegGuidedGradCAMPlusPlus:
    """Grad-CAM++ explainer for `SegGuidedHybridCNNViT`."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model
        self.target_layer = (
            target_layer
            if target_layer is not None
            else model.cnn_backbone.conv_head
        )

    def explain(
        self,
        orig_image: torch.Tensor,
        tumor_image: torch.Tensor,
        target_class: int | None = None,
    ) -> dict[str, Any]:
        """Compute Grad-CAM++ maps for a single `(1, 3, H, W)` or `(3, H, W)` sample."""
        if orig_image.ndim == 3:
            orig_image = orig_image.unsqueeze(0)
        if tumor_image.ndim == 3:
            tumor_image = tumor_image.unsqueeze(0)

        was_training = self.model.training
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        captured_acts: list[torch.Tensor] = []

        def _forward_hook(_module: nn.Module, _inp: Any, output: torch.Tensor) -> None:
            output.retain_grad()
            captured_acts.append(output)

        handle = self.target_layer.register_forward_hook(_forward_hook)
        try:
            logits = self.model(orig_image, tumor_image)
            probs = torch.softmax(logits, dim=-1)
            pred_class = int(torch.argmax(probs, dim=-1).item())
            cls_idx = pred_class if target_class is None else int(target_class)

            score = logits[0, cls_idx]
            score.backward()

            if len(captured_acts) < 1:
                raise RuntimeError("Target layer did not capture any activations.")

            h, w = int(orig_image.shape[-2]), int(orig_image.shape[-1])
            orig_act = captured_acts[0]
            if orig_act.grad is None:
                raise RuntimeError("Gradients were not retained for orig_image activations.")
            orig_cam = _compute_gradcam_pp_from_act_grad(orig_act, orig_act.grad, (h, w))

            tumor_cam = None
            if len(captured_acts) >= 2 and captured_acts[1].grad is not None:
                tumor_act = captured_acts[1]
                tumor_cam = _compute_gradcam_pp_from_act_grad(tumor_act, tumor_act.grad, (h, w))
        finally:
            handle.remove()
            self.model.zero_grad(set_to_none=True)
            if was_training:
                self.model.train()

        return {
            "pred_class": pred_class,
            "target_class": cls_idx,
            "probs": probs[0].detach().cpu().numpy(),
            "confidence": float(probs[0, pred_class].item()),
            "orig_cam": orig_cam,
            "tumor_cam": tumor_cam,
        }

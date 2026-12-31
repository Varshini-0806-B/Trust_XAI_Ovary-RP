"""SHAP explanations for the Segmentation-Guided Hybrid CNN-ViT model.

Uses `shap.PartitionExplainer` with an image blur masker (`blur(16,16)`) and
a configurable `max_evals` budget to keep CPU inference tractable.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import shap
import torch
import torch.nn as nn


class SegGuidedSHAPExplainer:
    """Partition-based SHAP explainer operating on `[0, 1]` RGB ultrasound images."""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        class_names: list[str],
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        max_evals: int = 80,
        batch_size: int = 16,
    ) -> None:
        self.model = model
        self.device = device
        self.class_names = class_names
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 1, 3)
        self.max_evals = int(max_evals)
        self.batch_size = int(batch_size)

    def _to_tensor(self, rgb_01: np.ndarray) -> torch.Tensor:
        norm = (rgb_01.astype(np.float32) - self.mean) / self.std
        return torch.from_numpy(norm).permute(0, 3, 1, 2).to(self.device)

    def explain(
        self,
        orig_rgb_01: np.ndarray,
        tumor_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> dict[str, Any]:
        """Compute SHAP attribution map for a single `(H, W, 3)` `[0, 1]` image.

        Note: Holds the predicted tumor-focused stream `tumor_tensor` fixed while
        perturbing `orig_rgb_01` to isolate the marginal contribution of original
        ultrasound regions under a bounded `max_evals` partition budget.
        """
        self.model.eval()
        if tumor_tensor.ndim == 3:
            tumor_tensor = tumor_tensor.unsqueeze(0)
        tumor_single = tumor_tensor.detach().to(self.device)

        orig_batch_in = orig_rgb_01[None, ...].astype(np.float32)
        with torch.no_grad():
            orig_t = self._to_tensor(orig_batch_in)
            logits = self.model(orig_t, tumor_single)
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
            pred_class = int(np.argmax(probs))

        cls_idx = pred_class if target_class is None else int(target_class)

        def _predict_fn(images_u8_or_01: np.ndarray) -> np.ndarray:
            arr = np.asarray(images_u8_or_01, dtype=np.float32)
            if arr.max() > 1.5:
                arr = arr / 255.0
            n = arr.shape[0]
            orig_b = self._to_tensor(arr)
            tumor_b = tumor_single.expand(n, -1, -1, -1)
            with torch.no_grad():
                out_logits = self.model(orig_b, tumor_b)
                out_probs = torch.softmax(out_logits, dim=-1).cpu().numpy()
            return out_probs

        # Pass uint8 [0, 255] to shap.maskers.Image for clean blur masking
        orig_u8 = np.clip(orig_rgb_01 * 255.0, 0, 255).astype(np.uint8)
        masker = shap.maskers.Image("blur(16,16)", orig_u8.shape)
        explainer = shap.Explainer(
            _predict_fn,
            masker,
            output_names=self.class_names,
        )
        shap_exp = explainer(
            orig_u8[None, ...],
            max_evals=self.max_evals,
            batch_size=self.batch_size,
            outputs=[cls_idx],
            silent=True,
        )

        # shap_exp.values has shape (1, H, W, 3, 1)
        vals = np.asarray(shap_exp.values)[0, ..., 0]
        # Signed pixel importance summed across RGB channels
        signed_map = vals.sum(axis=-1).astype(np.float32)
        abs_map = np.abs(signed_map)
        max_abs = float(abs_map.max())
        norm_abs = (abs_map / max_abs) if max_abs > 1e-8 else abs_map

        return {
            "pred_class": pred_class,
            "target_class": cls_idx,
            "confidence": float(probs[pred_class]),
            "signed_shap_map": signed_map,
            "abs_shap_norm": norm_abs.astype(np.float32),
            "max_evals": self.max_evals,
        }

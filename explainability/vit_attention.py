"""Vision Transformer Attention Rollout and Cross-Attention visualization."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ViTAttentionExtractor:
    """Extract ViT self-attention rollout and hybrid cross-attention maps."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model

    def explain(
        self,
        orig_image: torch.Tensor,
        tumor_image: torch.Tensor,
    ) -> dict[str, Any]:
        """Compute ViT Attention Rollout `(H, W)` and fusion stream weights."""
        if orig_image.ndim == 3:
            orig_image = orig_image.unsqueeze(0)
        if tumor_image.ndim == 3:
            tumor_image = tumor_image.unsqueeze(0)

        was_training = self.model.training
        self.model.eval()

        vit = self.model.vit_backbone
        attn_layers = [blk.attn for blk in vit.blocks]
        prev_fused_flags = [getattr(attn, "fused_attn", False) for attn in attn_layers]
        attn_matrices: list[torch.Tensor] = []
        handles = []

        def _attn_hook(_module: nn.Module, _inp: Any, output: torch.Tensor) -> None:
            attn_matrices.append(output.detach().cpu())

        try:
            for attn in attn_layers:
                if hasattr(attn, "fused_attn"):
                    attn.fused_attn = False
                handles.append(attn.attn_drop.register_forward_hook(_attn_hook))

            with torch.no_grad():
                logits, aux = self.model(orig_image, tumor_image, return_aux=True)
                probs = torch.softmax(logits, dim=-1)
                pred_class = int(torch.argmax(probs, dim=-1).item())
        finally:
            for h in handles:
                h.remove()
            for attn, prev in zip(attn_layers, prev_fused_flags):
                if hasattr(attn, "fused_attn"):
                    attn.fused_attn = prev
            if was_training:
                self.model.train()

        if not attn_matrices:
            raise RuntimeError("No ViT attention matrices were captured.")

        # Attention Rollout (Abnar & Zuidema, 2020)
        num_tokens = int(attn_matrices[0].shape[-1])
        rollout = torch.eye(num_tokens, dtype=torch.float32)
        for attn_mat in attn_matrices:
            # attn_mat: (1, num_heads, N, N) -> mean over heads
            attn_mean = attn_mat[0].mean(dim=0).float()
            attn_aug = 0.5 * attn_mean + 0.5 * torch.eye(num_tokens, dtype=torch.float32)
            attn_aug = attn_aug / attn_aug.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            rollout = attn_aug @ rollout

        # [CLS] token (index 0) attention to patch tokens (1..196)
        cls_to_patches = rollout[0, 1:]
        grid_size = int(round(np.sqrt(cls_to_patches.numel())))
        patch_map = cls_to_patches.reshape(1, 1, grid_size, grid_size)

        h_img, w_img = int(orig_image.shape[-2]), int(orig_image.shape[-1])
        rollout_up = F.interpolate(
            patch_map, size=(h_img, w_img), mode="bilinear", align_corners=False
        )
        rollout_np = rollout_up.squeeze().numpy()
        r_min, r_max = float(rollout_np.min()), float(rollout_np.max())
        if r_max - r_min > 1e-8:
            rollout_np = (rollout_np - r_min) / (r_max - r_min)
        else:
            rollout_np = np.zeros((h_img, w_img), dtype=np.float32)

        # Also extract ViT [CLS]-to-tumor-CNN cross-attention (7x7 -> 224x224)
        cross_tumor_np = None
        if "vit_to_tumor_attn" in aux:
            wt = aux["vit_to_tumor_attn"][0, 0].detach().cpu()  # (49,)
            g_c = int(round(np.sqrt(wt.numel())))
            wt_up = F.interpolate(
                wt.reshape(1, 1, g_c, g_c),
                size=(h_img, w_img),
                mode="bilinear",
                align_corners=False,
            ).squeeze().numpy()
            w_min, w_max = float(wt_up.min()), float(wt_up.max())
            if w_max - w_min > 1e-8:
                wt_up = (wt_up - w_min) / (w_max - w_min)
            cross_tumor_np = wt_up.astype(np.float32)

        return {
            "pred_class": pred_class,
            "confidence": float(probs[0, pred_class].item()),
            "rollout_map": rollout_np.astype(np.float32),
            "vit_to_tumor_map": cross_tumor_np,
            "stream_weights": aux["stream_weights"][0].detach().cpu().numpy(),
            "num_vit_layers": len(attn_matrices),
        }

"""Monte Carlo Dropout inference and uncertainty decomposition utilities."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

UNCERTAINTY_ELEVATED_MESSAGE = "Prediction uncertainty is elevated. Expert review is recommended."
UNCERTAINTY_NORMAL_MESSAGE = "Prediction uncertainty is within the validation-calibrated range."


def enable_mc_dropout(model: nn.Module) -> list[str]:
    """Set model to eval mode (preserving BatchNorm/LayerNorm), enabling Dropout layers only."""
    model.eval()
    enabled_layers: list[str] = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)) and float(module.p) > 0.0:
            module.train()
            enabled_layers.append(name)
    return enabled_layers


def compute_mc_statistics(
    logits_samples: torch.Tensor,
    temperature: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Compute mean probabilities, confidence, variance, entropy, and mutual information.

    Args:
        logits_samples: Tensor of shape (N, T, C) from T stochastic MC forward passes.
        temperature: Positive temperature scalar for post-hoc logit calibration.

    Returns:
        Dictionary of per-sample tensors.
    """
    if logits_samples.ndim != 3:
        raise ValueError(f"Expected logits_samples of shape (N, T, C), got {logits_samples.shape}")
    temp = max(1e-4, float(temperature))
    scaled_logits = logits_samples / temp
    probs_samples = torch.softmax(scaled_logits, dim=-1)  # (N, T, C)

    mean_probs = probs_samples.mean(dim=1)  # (N, C)
    confidence, pred_class = mean_probs.max(dim=-1)  # (N,)

    # Total predictive variance averaged across classes + variance of predicted class
    class_variances = probs_samples.var(dim=1, unbiased=False)  # (N, C)
    predictive_variance = class_variances.mean(dim=-1)  # (N,)
    pred_class_variance = class_variances.gather(1, pred_class.unsqueeze(-1)).squeeze(-1)

    eps = 1e-12
    # Total uncertainty: predictive entropy H[E_t(p_t)]
    predictive_entropy = -(mean_probs * torch.log(mean_probs.clamp(min=eps))).sum(dim=-1)
    # Aleatoric proxy: expected entropy E_t[H(p_t)]
    expected_entropy = -(probs_samples * torch.log(probs_samples.clamp(min=eps))).sum(dim=-1).mean(dim=1)
    # Epistemic uncertainty: BALD Mutual Information I[y; w | x]
    mutual_information = torch.clamp(predictive_entropy - expected_entropy, min=0.0)

    return {
        "mean_probs": mean_probs,
        "pred_class": pred_class,
        "confidence": confidence,
        "predictive_variance": predictive_variance,
        "pred_class_variance": pred_class_variance,
        "predictive_entropy": predictive_entropy,
        "expected_entropy": expected_entropy,
        "mutual_information": mutual_information,
    }


def _backbone_has_active_dropout(model: nn.Module) -> bool:
    """Check if CNN or ViT backbones contain any non-zero Dropout layers."""
    for attr in ("cnn_backbone", "vit_backbone"):
        sub = getattr(model, attr, None)
        if sub is not None:
            for mod in sub.modules():
                if isinstance(mod, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)) and float(mod.p) > 0.0:
                    return True
    return False


def mc_dropout_predict_batch(
    model: nn.Module,
    orig_images: torch.Tensor,
    tumor_images: torch.Tensor | None = None,
    num_samples: int = 20,
    temperature: float = 1.0,
    use_backbone_cache: bool = True,
) -> dict[str, Any]:
    """Run T stochastic MC Dropout passes on a batch and return logits + uncertainty stats.

    When `use_backbone_cache=True` and the pretrained backbones have no active dropout
    (`drop_rate=0.0`), backbone tokens are extracted once deterministically and T
    stochastic passes are run through the fusion + classifier layers (exact equivalence
    with T full passes, ~15x faster on CPU).
    """
    if num_samples < 2:
        raise ValueError(f"MC Dropout requires num_samples >= 2, got {num_samples}")

    enable_mc_dropout(model)
    can_cache = (
        use_backbone_cache
        and tumor_images is not None
        and hasattr(model, "_extract_cnn_tokens")
        and hasattr(model, "_extract_vit_tokens")
        and not _backbone_has_active_dropout(model)
    )

    logits_list: list[torch.Tensor] = []
    with torch.no_grad():
        if can_cache:
            cnn_orig = model._extract_cnn_tokens(orig_images, model.orig_view_embed)
            cnn_tumor = model._extract_cnn_tokens(tumor_images, model.tumor_view_embed)
            vit_cls, vit_patches = model._extract_vit_tokens(orig_images)
            for _ in range(num_samples):
                fused, _ = model.fusion(
                    cnn_tokens=cnn_orig,  # pragma: no cover (branch check)
                    vit_cls=vit_cls,
                    vit_patches=vit_patches,
                ) if hasattr(model.fusion, "cnn_tokens") else model.fusion(
                    cnn_orig_tokens=cnn_orig,
                    cnn_tumor_tokens=cnn_tumor,
                    vit_cls=vit_cls,
                    vit_patches=vit_patches,
                    return_attention=False,
                )
                logits_list.append(model.classifier(fused))
        else:
            for _ in range(num_samples):
                if tumor_images is not None:
                    out = model(orig_images, tumor_images)
                else:
                    out = model(orig_images)
                logits_list.append(out)

    logits_samples = torch.stack(logits_list, dim=1)  # (B, T, C)
    stats = compute_mc_statistics(logits_samples, temperature=temperature)
    stats["logits_samples"] = logits_samples
    return stats

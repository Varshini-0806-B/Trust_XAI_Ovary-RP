"""Unit and integration tests for Hybrid CNN-ViT model and training utilities."""

from __future__ import annotations

from pathlib import Path
import tempfile

import torch

from models.hybrid_cnn_vit import HybridCNNViT, build_hybrid_model
from training.train_hybrid import build_hybrid_scheduler, save_hybrid_checkpoint
from utils.io_utils import load_config


def test_hybrid_forward_aux_and_gradients() -> None:
    """Verify CNN + ViT extraction, cross-attention fusion, and gradient flow."""
    model = HybridCNNViT(
        cnn_backbone="efficientnet_b0",
        vit_backbone="vit_small_patch16_224",
        num_classes=8,
        pretrained=False,
        embed_dim=128,
        num_attention_heads=4,
        dropout=0.3,
    )
    x = torch.randn(2, 3, 224, 224)
    logits, aux = model(x, return_aux=True)

    assert logits.shape == (2, 8)
    assert aux["gate_weights"].shape == (2, 128)
    assert aux["fused_embedding"].shape == (2, 128)
    assert aux["cnn_to_vit_attn"].shape == (2, 49, 196)
    assert aux["vit_to_cnn_attn"].shape == (2, 1, 49)
    assert float(aux["gate_weights"].detach().min()) >= 0.0
    assert float(aux["gate_weights"].detach().max()) <= 1.0

    logits.sum().backward()
    assert model.classifier[-1].weight.grad is not None
    assert model.fusion.gate_mlp[0].weight.grad is not None
    assert model.cnn_proj[0].weight.grad is not None
    assert model.vit_proj[0].weight.grad is not None


def test_hybrid_parameter_groups_and_config_builder() -> None:
    """Verify differential learning rates between backbones and new fusion/head layers."""
    cfg = load_config()
    model = build_hybrid_model(cfg, pretrained=False)
    groups = model.get_parameter_groups(
        base_lr=float(cfg["training"]["learning_rate"]),
        backbone_lr_multiplier=float(cfg["training"]["backbone_lr_multiplier"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    assert len(groups) == 4
    assert groups[0]["lr"] < groups[2]["lr"]
    assert groups[1]["weight_decay"] == 0.0
    assert groups[3]["weight_decay"] == 0.0


def test_hybrid_checkpoint_save_and_inference_roundtrip() -> None:
    """Verify HybridCNNViT checkpoint saves and restores identical eval predictions."""
    cfg = load_config()
    model = build_hybrid_model(cfg, pretrained=False)
    model.eval()
    opt = torch.optim.AdamW(model.get_parameter_groups())
    sched = build_hybrid_scheduler(opt, cfg["training"])

    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        expected = model(x)

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "hybrid_test.pt"
        save_hybrid_checkpoint(
            path=ckpt_path,
            epoch=1,
            model=model,
            optimizer=opt,
            scheduler=sched,
            best_val_f1=0.62,
            best_val_acc=0.68,
            epochs_no_improve=0,
            history=[{"epoch": 1, "val_f1_macro": 0.62}],
            cfg=cfg,
        )
        loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model2 = build_hybrid_model(loaded["config"], pretrained=False)
        model2.load_state_dict(loaded["model_state_dict"])
        model2.eval()
        with torch.no_grad():
            actual = model2(x)
        assert torch.allclose(expected, actual, atol=1e-6)

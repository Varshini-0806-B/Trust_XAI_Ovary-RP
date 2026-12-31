"""Unit and integration tests for the proposed Segmentation-Guided Hybrid CNN-ViT."""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import torch

from models.attention_unet import AttentionUNet
from models.seg_guided_hybrid import (
    SegGuidedHybridCNNViT,
    build_seg_guided_hybrid_model,
    predict_end_to_end,
)
from preprocessing.seg_guided_dataset import SegGuidedMMOTUDataset
from preprocessing.tumor_focus import build_tumor_focused_numpy, build_tumor_focused_tensor
from training.train_seg_guided import build_seg_guided_scheduler, save_seg_guided_checkpoint
from utils.io_utils import get_project_root, load_config


def test_tumor_focus_crop_and_empty_mask_fallback() -> None:
    """Verify tumor-focused representation crops valid lesions and falls back safely on empty masks."""
    img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

    mask = np.zeros((224, 224), dtype=np.float32)
    mask[60:140, 70:150] = 0.95
    focused, meta = build_tumor_focused_numpy(img, mask, bg_alpha=0.30, context_margin=0.20)
    assert focused.shape == (224, 224, 3)
    assert focused.dtype == np.uint8
    assert meta["used_roi_crop"] is True

    empty_mask = np.zeros((224, 224), dtype=np.float32)
    focused_fb, meta_fb = build_tumor_focused_numpy(img, empty_mask, bg_alpha=0.30)
    assert focused_fb.shape == (224, 224, 3)
    assert meta_fb["used_roi_crop"] is False

    x_norm = torch.randn(3, 224, 224)
    t_img, _ = build_tumor_focused_tensor(x_norm, torch.from_numpy(mask))
    assert t_img.shape == (3, 224, 224)


def test_seg_guided_dataset_uses_predicted_masks_only() -> None:
    """Verify SegGuidedMMOTUDataset loads synchronized orig + tumor tensors from pred masks."""
    cfg = load_config()
    root = get_project_root()
    test_csv = root / cfg["data"]["splits_dir"] / "otu2d_test_with_pred_masks.csv"
    ds = SegGuidedMMOTUDataset(
        split_source=test_csv,
        data_cfg=cfg["data"],
        tumor_focus_cfg=cfg["seg_guided_hybrid"]["tumor_focus"],
        split="test",
        project_root=root,
        return_metadata=True,
        verify_files=True,
    )
    item = ds[0]
    assert item["orig_image"].shape == (3, 224, 224)
    assert item["tumor_image"].shape == (3, 224, 224)
    assert item["pred_mask"].shape == (224, 224)
    assert "predicted_masks" in item["pred_mask_rel_path"]
    assert 0 <= int(item["label"]) < 8


def test_seg_guided_hybrid_forward_grads_and_end_to_end() -> None:
    """Verify tri-stream cross-attention fusion, gradients, and end-to-end U-Net->Hybrid inference."""
    model = SegGuidedHybridCNNViT(
        cnn_backbone="efficientnet_b0",
        vit_backbone="vit_small_patch16_224",
        num_classes=8,
        pretrained=False,
        embed_dim=128,
        num_attention_heads=4,
    )
    orig = torch.randn(2, 3, 224, 224)
    tumor = torch.randn(2, 3, 224, 224)
    logits, aux = model(orig, tumor, return_aux=True)

    assert logits.shape == (2, 8)
    assert aux["stream_weights"].shape == (2, 3)
    assert torch.allclose(aux["stream_weights"].sum(dim=-1), torch.ones(2), atol=1e-5)
    assert aux["cnn_to_vit_attn"].shape == (2, 49, 196)
    assert aux["vit_to_tumor_attn"].shape == (2, 1, 49)

    logits.sum().backward()
    assert model.classifier[-1].weight.grad is not None
    assert model.fusion.stream_gate[0].weight.grad is not None
    assert model.fusion.cnn_view_gate[0].weight.grad is not None

    # End-to-end inference using AttentionUNet predicted masks
    unet = AttentionUNet(features=(16, 32, 64, 128, 256)).eval()
    e2e_logits, pred_probs, e2e_tumor, _ = predict_end_to_end(unet, model, orig)
    assert e2e_logits.shape == (2, 8)
    assert pred_probs.shape == (2, 224, 224)
    assert e2e_tumor.shape == (2, 3, 224, 224)


def test_seg_guided_checkpoint_roundtrip() -> None:
    """Verify checkpoint save/load reproduces identical evaluation logits."""
    cfg = load_config()
    model = build_seg_guided_hybrid_model(cfg, pretrained=False).eval()
    opt = torch.optim.AdamW(model.get_parameter_groups())
    sched = build_seg_guided_scheduler(opt, cfg["seg_guided_hybrid"]["training"])

    orig = torch.randn(1, 3, 224, 224)
    tumor = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        expected = model(orig, tumor)

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "sg_test.pt"
        save_seg_guided_checkpoint(
            path=ckpt_path,
            epoch=1,
            model=model,
            optimizer=opt,
            scheduler=sched,
            best_val_f1=0.60,
            best_val_acc=0.68,
            epochs_no_improve=0,
            history=[{"epoch": 1, "val_f1_macro": 0.60}],
            cfg=cfg,
        )
        loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model2 = build_seg_guided_hybrid_model(loaded["config"], pretrained=False).eval()
        model2.load_state_dict(loaded["model_state_dict"])
        with torch.no_grad():
            actual = model2(orig, tumor)
        assert torch.allclose(expected, actual, atol=1e-6)

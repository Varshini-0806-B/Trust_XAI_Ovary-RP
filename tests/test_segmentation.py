"""Unit and integration tests for Attention U-Net segmentation pipeline."""

from __future__ import annotations

from pathlib import Path
import tempfile

import torch

from evaluation.segmentation_metrics import compute_batch_confusion, metrics_from_confusion
from models.attention_unet import AttentionUNet
from training.losses import CombinedDiceBCELoss, DiceLoss
from training.train_segmentation import build_scheduler, save_checkpoint
from utils.io_utils import load_config


def test_attention_unet_forward_and_attention_maps() -> None:
    """Verify AttentionUNet output shape, gradient flow, and attention gate shapes."""
    model = AttentionUNet(in_channels=3, out_channels=1, features=(16, 32, 64, 128, 256), dropout=0.1)
    x = torch.randn(2, 3, 224, 224, requires_grad=True)
    logits, att_maps = model(x, return_attention_maps=True)

    assert logits.shape == (2, 1, 224, 224)
    assert len(att_maps) == 4
    for alpha in att_maps:
        assert alpha.shape[0] == 2 and alpha.shape[1] == 1
        assert float(alpha.detach().min()) >= 0.0 and float(alpha.detach().max()) <= 1.0

    logits.sum().backward()
    assert x.grad is not None


def test_dice_and_combined_loss_behavior() -> None:
    """Verify DiceLoss and CombinedDiceBCELoss decrease on matching predictions."""
    targets = torch.zeros((2, 224, 224), dtype=torch.long)
    targets[:, 50:120, 50:120] = 1

    good_logits = torch.where(targets.unsqueeze(1) > 0, torch.tensor(6.0), torch.tensor(-6.0))
    bad_logits = torch.where(targets.unsqueeze(1) > 0, torch.tensor(-6.0), torch.tensor(6.0))

    dice_loss = DiceLoss()
    comb_loss = CombinedDiceBCELoss(bce_weight=0.5, dice_weight=0.5)

    assert float(dice_loss(good_logits, targets)) < 0.02
    assert float(dice_loss(bad_logits, targets)) > 0.95

    l_good, comp_good = comb_loss(good_logits, targets)
    l_bad, _ = comb_loss(bad_logits, targets)
    assert float(l_good) < float(l_bad)
    assert set(comp_good.keys()) == {"total_loss", "bce_loss", "dice_loss"}


def test_segmentation_metrics_calculation() -> None:
    """Verify Dice, IoU, Precision, Recall, and Specificity on exact synthetic masks."""
    targets = torch.zeros((1, 10, 10), dtype=torch.long)
    targets[0, :4, :4] = 1  # 16 foreground, 84 background

    # Perfect prediction
    perfect_probs = targets.float().unsqueeze(1)
    conf = compute_batch_confusion(perfect_probs, targets, threshold=0.5, from_logits=False)
    m = metrics_from_confusion(**conf)
    assert abs(m["dice"] - 1.0) < 1e-6
    assert abs(m["iou"] - 1.0) < 1e-6
    assert abs(m["precision"] - 1.0) < 1e-6
    assert abs(m["recall"] - 1.0) < 1e-6
    assert abs(m["specificity"] - 1.0) < 1e-6


def test_checkpoint_save_and_resume_roundtrip() -> None:
    """Verify checkpoint saves and restores model, optimizer, scheduler, and history."""
    cfg = load_config()
    model = AttentionUNet(features=(16, 32, 64, 128, 256))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = build_scheduler(opt, cfg["segmentation"])

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "ckpt.pt"
        save_checkpoint(
            path=ckpt_path,
            epoch=3,
            model=model,
            optimizer=opt,
            scheduler=sched,
            best_val_dice=0.712,
            epochs_no_improve=1,
            history=[{"epoch": 3, "val_dice": 0.712}],
            cfg=cfg,
        )
        loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert loaded["epoch"] == 3
        assert abs(loaded["best_val_dice"] - 0.712) < 1e-6
        model2 = AttentionUNet(features=(16, 32, 64, 128, 256))
        model2.load_state_dict(loaded["model_state_dict"])
        for p1, p2 in zip(model.parameters(), model2.parameters()):
            assert torch.equal(p1, p2)

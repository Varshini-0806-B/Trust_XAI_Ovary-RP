"""Training pipeline for Attention U-Net ovarian tumor segmentation.

Supports:
  - Combined Dice + Binary Cross-Entropy (BCEWithLogits) loss
  - AdamW optimizer + LR scheduler (CosineAnnealingLR / ReduceLROnPlateau)
  - Early stopping strictly monitored on validation Dice (never test set)
  - Best & last checkpoint persistence + full training resume (--resume)
  - Fast verification smoke test (--smoke-test) before full training
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from evaluation.segmentation_metrics import compute_batch_confusion, metrics_from_confusion
from models.attention_unet import AttentionUNet
from preprocessing.dataset import build_dataloaders
from training.losses import CombinedDiceBCELoss
from utils.device import inspect_device
from utils.io_utils import ensure_dir, get_project_root, load_config, save_json
from utils.logging_utils import log_environment_summary, setup_logger
from utils.reproducibility import set_seed


def build_scheduler(optimizer: torch.optim.Optimizer, seg_cfg: dict[str, Any]) -> Any:
    """Construct configurable LR scheduler."""
    sched_name = str(seg_cfg.get("scheduler", "reduce_on_plateau")).strip().lower()
    if sched_name == "reduce_on_plateau":
        return ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=float(seg_cfg.get("scheduler_factor", 0.5)),
            patience=int(seg_cfg.get("scheduler_patience", 4)),
            min_lr=float(seg_cfg.get("min_lr", 1e-6)),
        )
    if sched_name == "cosine":
        return CosineAnnealingLR(
            optimizer,
            T_max=int(seg_cfg.get("epochs", 50)),
            eta_min=float(seg_cfg.get("min_lr", 1e-6)),
        )
    raise ValueError(f"Unsupported scheduler '{sched_name}'. Use 'reduce_on_plateau' or 'cosine'.")


def run_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: CombinedDiceBCELoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip_norm: float = 1.0,
    threshold: float = 0.5,
    max_batches: int | None = None,
    logger: Any | None = None,
    phase: str = "train",
) -> dict[str, float]:
    """Run one training or validation epoch and return averaged losses and metrics."""
    is_train = optimizer is not None
    model.train(is_train)

    total_losses: list[float] = []
    bce_losses: list[float] = []
    dice_losses: list[float] = []
    tp_all: list[np.ndarray] = []
    fp_all: list[np.ndarray] = []
    fn_all: list[np.ndarray] = []
    tn_all: list[np.ndarray] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch_idx, (images, masks) in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            images = images.to(device)
            if device.type == "cpu":
                images = images.to(memory_format=torch.channels_last)
            masks = masks.to(device)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss, comp = criterion(logits, masks)

            if is_train:
                loss.backward()
                if grad_clip_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()

            total_losses.append(comp["total_loss"])
            bce_losses.append(comp["bce_loss"])
            dice_losses.append(comp["dice_loss"])

            conf = compute_batch_confusion(logits.detach(), masks.detach(), threshold=threshold, from_logits=True)
            tp_all.append(conf["tp"])
            fp_all.append(conf["fp"])
            fn_all.append(conf["fn"])
            tn_all.append(conf["tn"])

            if logger is not None and is_train and ((batch_idx + 1) % 20 == 0 or (batch_idx + 1) == len(loader)):
                logger.info(
                    "  [%s] batch %d/%d | avg_loss=%.4f",
                    phase,
                    batch_idx + 1,
                    len(loader),
                    float(np.mean(total_losses)),
                )

    metrics = metrics_from_confusion(
        tp=np.concatenate(tp_all),
        fp=np.concatenate(fp_all),
        fn=np.concatenate(fn_all),
        tn=np.concatenate(tn_all),
    )
    metrics["loss"] = float(np.mean(total_losses))
    metrics["bce_loss"] = float(np.mean(bce_losses))
    metrics["dice_loss"] = float(np.mean(dice_losses))
    return metrics


def save_checkpoint(
    path: Path,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    best_val_dice: float,
    epochs_no_improve: int,
    history: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> None:
    """Persist full training state for best model selection and clean resume."""
    ensure_dir(path.parent)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_dice": float(best_val_dice),
            "epochs_no_improve": int(epochs_no_improve),
            "history": history,
            "config": cfg,
        },
        path,
    )


def run_smoke_test(
    cfg: dict[str, Any],
    device: torch.device,
    project_root: Path,
    logger: Any,
) -> None:
    """Verify forward pass, loss, backward gradients, optimizer update, and checkpoint save/resume."""
    seg_cfg = cfg["segmentation"]
    smoke_cfg = dict(cfg)
    smoke_data = dict(cfg["data"])
    smoke_data["batch_size"] = min(4, int(seg_cfg.get("batch_size", 16)))
    smoke_cfg["data"] = smoke_data

    loaders = build_dataloaders(smoke_cfg, task="segmentation", project_root=project_root)
    model = AttentionUNet(
        in_channels=int(seg_cfg.get("in_channels", 3)),
        out_channels=int(seg_cfg.get("out_channels", 1)),
        features=tuple(int(x) for x in seg_cfg.get("features", [16, 32, 64, 128, 256])),
        dropout=float(seg_cfg.get("dropout", 0.1)),
    ).to(device)
    if device.type == "cpu":
        model = model.to(memory_format=torch.channels_last)

    criterion = CombinedDiceBCELoss(
        bce_weight=float(seg_cfg.get("bce_weight", 0.5)),
        dice_weight=float(seg_cfg.get("dice_weight", 0.5)),
    ).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(seg_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(seg_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = build_scheduler(optimizer, seg_cfg)

    before_weight = model.head.weight.detach().clone()
    train_metrics = run_one_epoch(
        model=model,
        loader=loaders["train"],
        criterion=criterion,
        device=device,
        optimizer=optimizer,
        grad_clip_norm=float(seg_cfg.get("grad_clip_norm", 1.0)),
        threshold=float(seg_cfg.get("threshold", 0.5)),
        max_batches=2,
    )
    after_weight = model.head.weight.detach().clone()
    weight_delta = float(torch.norm(after_weight - before_weight).item())
    if weight_delta <= 0.0:
        raise RuntimeError("Smoke test failed: optimizer did not update model weights.")

    val_metrics = run_one_epoch(
        model=model,
        loader=loaders["val"],
        criterion=criterion,
        device=device,
        optimizer=None,
        threshold=float(seg_cfg.get("threshold", 0.5)),
        max_batches=2,
    )

    smoke_ckpt = project_root / cfg["paths"]["checkpoints"] / "attention_unet_smoke_test.pt"
    save_checkpoint(
        path=smoke_ckpt,
        epoch=1,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        best_val_dice=val_metrics["dice"],
        epochs_no_improve=0,
        history=[{"epoch": 1, "train_loss": train_metrics["loss"], "val_dice": val_metrics["dice"]}],
        cfg=cfg,
    )
    loaded = torch.load(smoke_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(loaded["model_state_dict"])
    smoke_ckpt.unlink(missing_ok=True)

    logger.info(
        "Smoke test PASSED | weight_delta=%.6f train_loss=%.4f val_loss=%.4f val_dice=%.4f val_iou=%.4f",
        weight_delta,
        train_metrics["loss"],
        val_metrics["loss"],
        val_metrics["dice"],
        val_metrics["iou"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Attention U-Net for ovarian tumor segmentation.")
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config file.")
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--smoke-test", action="store_true", help="Run 2-batch smoke test only.")
    parser.add_argument("--resume", type=Path, default=None, help="Path to checkpoint to resume from.")
    args = parser.parse_args()

    project_root = get_project_root()
    cfg = load_config(args.config)
    seg_cfg = cfg["segmentation"]
    if args.epochs is not None:
        seg_cfg["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        seg_cfg["batch_size"] = int(args.batch_size)

    # Align data batch_size with segmentation batch_size for DataLoader construction
    train_cfg = dict(cfg)
    train_cfg["data"] = dict(cfg["data"])
    train_cfg["data"]["batch_size"] = int(seg_cfg.get("batch_size", cfg["data"]["batch_size"]))

    seed = int(cfg["project"]["seed"])
    set_seed(seed, deterministic=bool(cfg["project"].get("deterministic", True)))
    device_info = inspect_device(
        preferred=str(cfg["device"].get("preferred", "auto")),
        cpu_threads=cfg["device"].get("cpu_threads"),
    )
    device = device_info.device

    logger = setup_logger(
        "train_segmentation",
        log_dir=project_root / cfg["paths"]["logs"],
        log_file="segmentation_training.log",
        level=str(cfg["logging"].get("level", "INFO")),
    )
    log_environment_summary(logger, device_info)

    if args.smoke_test:
        run_smoke_test(train_cfg, device, project_root, logger)
        return

    loaders = build_dataloaders(train_cfg, task="segmentation", project_root=project_root)
    features = tuple(int(x) for x in seg_cfg.get("features", [16, 32, 64, 128, 256]))
    model = AttentionUNet(
        in_channels=int(seg_cfg.get("in_channels", 3)),
        out_channels=int(seg_cfg.get("out_channels", 1)),
        features=features,
        dropout=float(seg_cfg.get("dropout", 0.1)),
    ).to(device)
    if device.type == "cpu":
        model = model.to(memory_format=torch.channels_last)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "AttentionUNet initialized | features=%s params=%s trainable=%s batch_size=%d",
        features,
        f"{total_params:,}",
        f"{trainable_params:,}",
        train_cfg["data"]["batch_size"],
    )

    criterion = CombinedDiceBCELoss(
        bce_weight=float(seg_cfg.get("bce_weight", 0.5)),
        dice_weight=float(seg_cfg.get("dice_weight", 0.5)),
    ).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(seg_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(seg_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = build_scheduler(optimizer, seg_cfg)

    start_epoch = 1
    best_val_dice = -1.0
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []

    ckpt_dir = ensure_dir(project_root / cfg["paths"]["checkpoints"])
    best_ckpt_path = ckpt_dir / "attention_unet_best.pt"
    last_ckpt_path = ckpt_dir / "attention_unet_last.pt"
    save_json(train_cfg, ckpt_dir / "attention_unet_config.json")

    if args.resume is not None:
        resume_path = args.resume if args.resume.is_absolute() else (project_root / args.resume)
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if device.type == "cpu":
            model = model.to(memory_format=torch.channels_last)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_dice = float(ckpt["best_val_dice"])
        epochs_no_improve = int(ckpt["epochs_no_improve"])
        history = list(ckpt["history"])
        logger.info("Resumed training from %s at epoch %d (best_val_dice=%.4f)", resume_path, start_epoch, best_val_dice)

    max_epochs = int(seg_cfg.get("epochs", 50))
    patience = int(seg_cfg.get("early_stopping_patience", 10))
    grad_clip = float(seg_cfg.get("grad_clip_norm", 1.0))
    threshold = float(seg_cfg.get("threshold", 0.5))
    sched_name = str(seg_cfg.get("scheduler", "reduce_on_plateau")).strip().lower()

    tables_dir = ensure_dir(project_root / cfg["paths"]["results_tables"])

    for epoch in range(start_epoch, max_epochs + 1):
        t0 = time.perf_counter()
        train_metrics = run_one_epoch(
            model=model,
            loader=loaders["train"],
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            grad_clip_norm=grad_clip,
            threshold=threshold,
            logger=logger,
            phase=f"Ep {epoch:02d}",
        )
        val_metrics = run_one_epoch(
            model=model,
            loader=loaders["val"],
            criterion=criterion,
            device=device,
            optimizer=None,
            threshold=threshold,
        )
        epoch_sec = time.perf_counter() - t0
        current_lr = float(optimizer.param_groups[0]["lr"])

        if sched_name == "reduce_on_plateau":
            scheduler.step(val_metrics["dice"])
        else:
            scheduler.step()

        row = {
            "epoch": epoch,
            "lr": current_lr,
            "epoch_time_sec": round(epoch_sec, 2),
            "train_loss": train_metrics["loss"],
            "train_bce_loss": train_metrics["bce_loss"],
            "train_dice_loss": train_metrics["dice_loss"],
            "train_dice": train_metrics["dice"],
            "train_iou": train_metrics["iou"],
            "val_loss": val_metrics["loss"],
            "val_bce_loss": val_metrics["bce_loss"],
            "val_dice_loss": val_metrics["dice_loss"],
            "val_dice": val_metrics["dice"],
            "val_iou": val_metrics["iou"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_specificity": val_metrics["specificity"],
        }
        history.append(row)

        improved = val_metrics["dice"] > best_val_dice
        if improved:
            best_val_dice = val_metrics["dice"]
            epochs_no_improve = 0
            save_checkpoint(
                path=best_ckpt_path,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                best_val_dice=best_val_dice,
                epochs_no_improve=epochs_no_improve,
                history=history,
                cfg=train_cfg,
            )
        else:
            epochs_no_improve += 1

        save_checkpoint(
            path=last_ckpt_path,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            best_val_dice=best_val_dice,
            epochs_no_improve=epochs_no_improve,
            history=history,
            cfg=train_cfg,
        )
        pd.DataFrame(history).to_csv(tables_dir / "segmentation_history.csv", index=False)
        save_json(history, tables_dir / "segmentation_history.json")

        logger.info(
            "Epoch %02d/%02d (%.1fs) | lr=%.2e | train_loss=%.4f train_dice=%.4f | val_loss=%.4f val_dice=%.4f val_iou=%.4f%s",
            epoch,
            max_epochs,
            epoch_sec,
            current_lr,
            train_metrics["loss"],
            train_metrics["dice"],
            val_metrics["loss"],
            val_metrics["dice"],
            val_metrics["iou"],
            " [BEST]" if improved else "",
        )

        if epochs_no_improve >= patience:
            logger.info("Early stopping triggered after %d epochs without validation Dice improvement.", patience)
            break

    logger.info("Segmentation training finished. Best validation Dice: %.4f (saved at %s)", best_val_dice, best_ckpt_path)


if __name__ == "__main__":
    main()

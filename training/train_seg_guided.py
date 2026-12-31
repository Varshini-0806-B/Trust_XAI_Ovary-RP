"""Training pipeline for the proposed Segmentation-Guided Hybrid CNN-ViT model."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from evaluation.classification_metrics import compute_classification_metrics
from models.seg_guided_hybrid import SegGuidedHybridCNNViT, build_seg_guided_hybrid_model
from preprocessing.seg_guided_dataset import (
    build_seg_guided_dataloaders,
    compute_class_weights,
)
from utils.device import inspect_device
from utils.io_utils import ensure_dir, get_project_root, load_config, save_json
from utils.logging_utils import log_environment_summary, setup_logger
from utils.reproducibility import set_seed


def build_seg_guided_scheduler(optimizer: torch.optim.Optimizer, train_cfg: dict[str, Any]) -> Any:
    """Cosine annealing with linear warmup."""
    epochs = int(train_cfg.get("epochs", 15))
    warmup_epochs = max(0, min(epochs - 1, int(train_cfg.get("warmup_epochs", 2))))
    min_lr = float(train_cfg.get("min_lr", 1e-6))

    if warmup_epochs > 0:
        warmup = LinearLR(optimizer, start_factor=0.25, end_factor=1.0, total_iters=warmup_epochs)
        cosine = CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs), eta_min=min_lr)
        return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])
    return CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=min_lr)


def run_seg_guided_epoch(
    model: SegGuidedHybridCNNViT,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: list[str],
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip_norm: float = 1.0,
    max_batches: int | None = None,
    logger: Any | None = None,
    phase: str = "train",
) -> dict[str, Any]:
    """Run one epoch of Segmentation-Guided Hybrid CNN-ViT training or validation."""
    is_train = optimizer is not None
    model.train(is_train)

    losses: list[float] = []
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    stream_w_list: list[np.ndarray] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch_idx, (orig_imgs, tumor_imgs, labels) in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            orig_imgs = orig_imgs.to(device)
            tumor_imgs = tumor_imgs.to(device)
            labels = labels.to(device)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits, aux = model(orig_imgs, tumor_imgs, return_aux=True)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                if grad_clip_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()

            probs = torch.softmax(logits.detach(), dim=1).cpu().numpy()
            losses.append(float(loss.detach().item()))
            all_probs.append(probs)
            all_targets.append(labels.detach().cpu().numpy())
            stream_w_list.append(aux["stream_weights"].detach().cpu().numpy())

            if logger is not None and is_train and ((batch_idx + 1) % 20 == 0 or (batch_idx + 1) == len(loader)):
                sw = np.concatenate(stream_w_list, axis=0).mean(axis=0)
                logger.info(
                    "  [%s] batch %d/%d | avg_loss=%.4f | gates(orig/tumor/vit)=(%.2f/%.2f/%.2f)",
                    phase,
                    batch_idx + 1,
                    len(loader),
                    float(np.mean(losses)),
                    float(sw[0]),
                    float(sw[1]),
                    float(sw[2]),
                )

    y_prob = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    sw_mean = np.concatenate(stream_w_list, axis=0).mean(axis=0)
    metrics = compute_classification_metrics(y_true=y_true, y_prob=y_prob, class_names=class_names)
    metrics["loss"] = float(np.mean(losses))
    metrics["w_cnn_orig"] = float(sw_mean[0])
    metrics["w_cnn_tumor"] = float(sw_mean[1])
    metrics["w_vit_orig"] = float(sw_mean[2])
    return metrics


def save_seg_guided_checkpoint(
    path: Path,
    epoch: int,
    model: SegGuidedHybridCNNViT,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    best_val_f1: float,
    best_val_acc: float,
    epochs_no_improve: int,
    history: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> None:
    """Save full training state for evaluation and clean resume."""
    ensure_dir(path.parent)
    torch.save(
        {
            "model_key": "seg_guided_hybrid",
            "cnn_backbone": model.cnn_backbone_name,
            "vit_backbone": model.vit_backbone_name,
            "epoch": int(epoch),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_f1": float(best_val_f1),
            "best_val_acc": float(best_val_acc),
            "epochs_no_improve": int(epochs_no_improve),
            "history": history,
            "config": cfg,
        },
        path,
    )


def run_smoke_test(cfg: dict[str, Any], device: torch.device, project_root: Path, logger: Any) -> None:
    """Verify dual-view forward pass, tri-stream fusion, backprop, weight update, and checkpoint."""
    smoke_cfg = dict(cfg)
    smoke_cfg["seg_guided_hybrid"] = dict(cfg["seg_guided_hybrid"])
    smoke_cfg["seg_guided_hybrid"]["training"] = dict(cfg["seg_guided_hybrid"]["training"])
    smoke_cfg["seg_guided_hybrid"]["training"]["batch_size"] = 4

    loaders = build_seg_guided_dataloaders(smoke_cfg, project_root=project_root)
    class_names = list(smoke_cfg["data"]["class_names"])
    model = build_seg_guided_hybrid_model(smoke_cfg).to(device)

    train_cfg = smoke_cfg["seg_guided_hybrid"]["training"]
    weights = (
        compute_class_weights(loaders["train"].dataset.df, num_classes=len(class_names)).to(device)
        if train_cfg.get("class_weighted_loss", True)
        else None
    )
    criterion = nn.CrossEntropyLoss(
        weight=weights,
        label_smoothing=float(train_cfg.get("label_smoothing", 0.05)),
    )
    optimizer = AdamW(
        model.get_parameter_groups(
            base_lr=float(train_cfg.get("learning_rate", 4e-4)),
            backbone_lr_multiplier=float(train_cfg.get("backbone_lr_multiplier", 0.15)),
            weight_decay=float(train_cfg.get("weight_decay", 1e-3)),
        )
    )
    scheduler = build_seg_guided_scheduler(optimizer, train_cfg)

    head_w0 = model.classifier[-1].weight.detach().clone()
    gate_w0 = model.fusion.stream_gate[0].weight.detach().clone()

    train_m = run_seg_guided_epoch(
        model=model,
        loader=loaders["train"],
        criterion=criterion,
        device=device,
        class_names=class_names,
        optimizer=optimizer,
        grad_clip_norm=float(train_cfg.get("grad_clip_norm", 1.0)),
        max_batches=2,
    )
    head_delta = float(torch.norm(model.classifier[-1].weight.detach() - head_w0).item())
    gate_delta = float(torch.norm(model.fusion.stream_gate[0].weight.detach() - gate_w0).item())
    if head_delta <= 0.0 or gate_delta <= 0.0:
        raise RuntimeError(f"Smoke test failed: head_delta={head_delta}, gate_delta={gate_delta}")

    val_m = run_seg_guided_epoch(
        model=model,
        loader=loaders["val"],
        criterion=criterion,
        device=device,
        class_names=class_names,
        optimizer=None,
        max_batches=2,
    )

    smoke_ckpt = project_root / cfg["paths"]["checkpoints"] / "seg_guided_hybrid_smoke_test.pt"
    save_seg_guided_checkpoint(
        path=smoke_ckpt,
        epoch=1,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        best_val_f1=val_m["f1_macro"],
        best_val_acc=val_m["accuracy"],
        epochs_no_improve=0,
        history=[{"epoch": 1, "train_loss": train_m["loss"], "val_f1_macro": val_m["f1_macro"]}],
        cfg=smoke_cfg,
    )
    loaded = torch.load(smoke_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(loaded["model_state_dict"])
    smoke_ckpt.unlink(missing_ok=True)

    logger.info(
        "Smoke test PASSED [SegGuidedHybridCNNViT] | head_delta=%.6f gate_delta=%.6f train_loss=%.4f val_loss=%.4f gates=(%.2f/%.2f/%.2f)",
        head_delta,
        gate_delta,
        train_m["loss"],
        val_m["loss"],
        val_m["w_cnn_orig"],
        val_m["w_cnn_tumor"],
        val_m["w_vit_orig"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train proposed Seg-Guided Hybrid CNN-ViT.")
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config.")
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override fusion/head learning rate.")
    parser.add_argument("--smoke-test", action="store_true", help="Run 2-batch smoke test only.")
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint path to resume training.")
    args = parser.parse_args()

    project_root = get_project_root()
    cfg = load_config(args.config)
    sg_cfg = dict(cfg["seg_guided_hybrid"])
    train_cfg = dict(sg_cfg["training"])
    if args.epochs is not None:
        train_cfg["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        train_cfg["batch_size"] = int(args.batch_size)
    if args.lr is not None:
        train_cfg["learning_rate"] = float(args.lr)
    sg_cfg["training"] = train_cfg

    run_cfg = dict(cfg)
    run_cfg["seg_guided_hybrid"] = sg_cfg

    seed = int(cfg["project"]["seed"])
    set_seed(seed, deterministic=bool(cfg["project"].get("deterministic", True)))
    device_info = inspect_device(
        preferred=str(cfg["device"].get("preferred", "auto")),
        cpu_threads=cfg["device"].get("cpu_threads"),
    )
    device = device_info.device

    logger = setup_logger(
        "train_seg_guided_hybrid",
        log_dir=project_root / cfg["paths"]["logs"],
        log_file="seg_guided_hybrid_training.log",
        level=str(cfg["logging"].get("level", "INFO")),
    )
    log_environment_summary(logger, device_info)

    if args.smoke_test:
        run_smoke_test(run_cfg, device, project_root, logger)
        return

    loaders = build_seg_guided_dataloaders(run_cfg, project_root=project_root)
    class_names = list(run_cfg["data"]["class_names"])
    num_classes = len(class_names)

    model = build_seg_guided_hybrid_model(run_cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Initialized SegGuidedHybridCNNViT (shared %s + %s) | embed_dim=%d | params=%s trainable=%s",
        model.cnn_backbone_name,
        model.vit_backbone_name,
        model.embed_dim,
        f"{total_params:,}",
        f"{trainable_params:,}",
    )

    train_df = loaders["train"].dataset.df
    class_weights = (
        compute_class_weights(train_df, num_classes=num_classes).to(device)
        if train_cfg.get("class_weighted_loss", True)
        else None
    )
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=float(train_cfg.get("label_smoothing", 0.05)),
    )
    optimizer = AdamW(
        model.get_parameter_groups(
            base_lr=float(train_cfg.get("learning_rate", 4e-4)),
            backbone_lr_multiplier=float(train_cfg.get("backbone_lr_multiplier", 0.15)),
            weight_decay=float(train_cfg.get("weight_decay", 1e-3)),
        )
    )
    scheduler = build_seg_guided_scheduler(optimizer, train_cfg)

    start_epoch = 1
    best_val_f1 = -1.0
    best_val_acc = 0.0
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []

    ckpt_dir = ensure_dir(project_root / cfg["paths"]["checkpoints"])
    best_ckpt_path = ckpt_dir / "seg_guided_hybrid_best.pt"
    last_ckpt_path = ckpt_dir / "seg_guided_hybrid_last.pt"
    save_json(
        {
            "model_key": "seg_guided_hybrid",
            "seg_guided_hybrid_cfg": sg_cfg,
            "data_cfg": run_cfg["data"],
            "segmentation_mask_source": "checkpoints/attention_unet_best.pt (predicted masks only)",
            "cnn_pretrained_source": model.cnn_pretrained_cfg.get("hf_hub_id", ""),
            "vit_pretrained_source": model.vit_pretrained_cfg.get("hf_hub_id", ""),
        },
        ckpt_dir / "seg_guided_hybrid_config.json",
    )

    if args.resume is not None:
        resume_path = args.resume if args.resume.is_absolute() else (project_root / args.resume)
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_f1 = float(ckpt["best_val_f1"])
        best_val_acc = float(ckpt["best_val_acc"])
        epochs_no_improve = int(ckpt["epochs_no_improve"])
        history = list(ckpt["history"])
        logger.info("Resumed SegGuidedHybridCNNViT from %s at epoch %d (best_val_f1=%.4f)", resume_path, start_epoch, best_val_f1)

    max_epochs = int(train_cfg.get("epochs", 15))
    patience = int(train_cfg.get("early_stopping_patience", 5))
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))
    tables_dir = ensure_dir(project_root / cfg["paths"]["results_tables"])

    for epoch in range(start_epoch, max_epochs + 1):
        t0 = time.perf_counter()
        train_m = run_seg_guided_epoch(
            model=model,
            loader=loaders["train"],
            criterion=criterion,
            device=device,
            class_names=class_names,
            optimizer=optimizer,
            grad_clip_norm=grad_clip,
            logger=logger,
            phase=f"SegGuided Ep {epoch:02d}",
        )
        val_m = run_seg_guided_epoch(
            model=model,
            loader=loaders["val"],
            criterion=criterion,
            device=device,
            class_names=class_names,
            optimizer=None,
        )
        epoch_sec = time.perf_counter() - t0
        bb_lr = float(optimizer.param_groups[0]["lr"])
        head_lr = float(optimizer.param_groups[2]["lr"])

        scheduler.step()

        row = {
            "epoch": epoch,
            "head_lr": head_lr,
            "backbone_lr": bb_lr,
            "epoch_time_sec": round(epoch_sec, 2),
            "train_loss": train_m["loss"],
            "train_acc": train_m["accuracy"],
            "train_f1_macro": train_m["f1_macro"],
            "val_loss": val_m["loss"],
            "val_acc": val_m["accuracy"],
            "val_precision_macro": val_m["precision_macro"],
            "val_recall_macro": val_m["recall_macro"],
            "val_f1_macro": val_m["f1_macro"],
            "val_f1_weighted": val_m["f1_weighted"],
            "val_roc_auc_macro": val_m["roc_auc_macro"],
            "val_w_cnn_orig": val_m["w_cnn_orig"],
            "val_w_cnn_tumor": val_m["w_cnn_tumor"],
            "val_w_vit_orig": val_m["w_vit_orig"],
        }
        history.append(row)

        improved = val_m["f1_macro"] > best_val_f1
        if improved:
            best_val_f1 = val_m["f1_macro"]
            best_val_acc = val_m["accuracy"]
            epochs_no_improve = 0
            save_seg_guided_checkpoint(
                path=best_ckpt_path,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                best_val_f1=best_val_f1,
                best_val_acc=best_val_acc,
                epochs_no_improve=epochs_no_improve,
                history=history,
                cfg=run_cfg,
            )
        else:
            epochs_no_improve += 1

        save_seg_guided_checkpoint(
            path=last_ckpt_path,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            best_val_f1=best_val_f1,
            best_val_acc=best_val_acc,
            epochs_no_improve=epochs_no_improve,
            history=history,
            cfg=run_cfg,
        )
        pd.DataFrame(history).to_csv(tables_dir / "seg_guided_hybrid_history.csv", index=False)
        save_json(history, tables_dir / "seg_guided_hybrid_history.json")

        logger.info(
            "Epoch %02d/%02d (%.1fs) | lr=(%.1e/%.1e) | train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f val_f1=%.4f val_auc=%.4f gates=(%.2f/%.2f/%.2f)%s",
            epoch,
            max_epochs,
            epoch_sec,
            bb_lr,
            head_lr,
            train_m["loss"],
            train_m["accuracy"],
            val_m["loss"],
            val_m["accuracy"],
            val_m["f1_macro"],
            val_m["roc_auc_macro"],
            val_m["w_cnn_orig"],
            val_m["w_cnn_tumor"],
            val_m["w_vit_orig"],
            " [BEST]" if improved else "",
        )

        if epochs_no_improve >= patience:
            logger.info("Early stopping triggered after %d epochs without validation Macro-F1 improvement.", patience)
            break

    logger.info(
        "Training complete for SegGuidedHybridCNNViT | best_val_f1=%.4f | best_val_acc=%.4f | checkpoint=%s",
        best_val_f1,
        best_val_acc,
        best_ckpt_path,
    )


if __name__ == "__main__":
    main()

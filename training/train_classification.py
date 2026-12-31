"""Training pipeline for baseline ovarian tumor classifiers (EfficientNet-B0, ViT-S/16)."""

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
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from evaluation.classification_metrics import compute_classification_metrics
from models.classifiers import BaselineClassifier, build_baseline_model
from preprocessing.dataset import build_dataloaders, compute_class_weights
from utils.device import inspect_device
from utils.io_utils import ensure_dir, get_project_root, load_config, save_json
from utils.logging_utils import log_environment_summary, setup_logger
from utils.reproducibility import set_seed


def build_cls_scheduler(optimizer: torch.optim.Optimizer, model_cfg: dict[str, Any]) -> Any:
    """Create LR scheduler for classification baseline."""
    sched_name = str(model_cfg.get("scheduler", "cosine")).strip().lower()
    if sched_name == "cosine":
        return CosineAnnealingLR(
            optimizer,
            T_max=int(model_cfg.get("epochs", 25)),
            eta_min=float(model_cfg.get("min_lr", 1e-6)),
        )
    if sched_name == "reduce_on_plateau":
        return ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=3,
            min_lr=float(model_cfg.get("min_lr", 1e-6)),
        )
    raise ValueError(f"Unsupported scheduler '{sched_name}'.")


def run_cls_epoch(
    model: nn.Module,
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
    """Run one classification training or validation epoch."""
    is_train = optimizer is not None
    model.train(is_train)

    losses: list[float] = []
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch_idx, (images, labels) in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            images = images.to(device)
            labels = labels.to(device)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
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

            if logger is not None and is_train and ((batch_idx + 1) % 20 == 0 or (batch_idx + 1) == len(loader)):
                logger.info(
                    "  [%s] batch %d/%d | avg_loss=%.4f",
                    phase,
                    batch_idx + 1,
                    len(loader),
                    float(np.mean(losses)),
                )

    y_prob = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    metrics = compute_classification_metrics(y_true=y_true, y_prob=y_prob, class_names=class_names)
    metrics["loss"] = float(np.mean(losses))
    return metrics


def save_cls_checkpoint(
    path: Path,
    model_key: str,
    epoch: int,
    model: BaselineClassifier,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    best_val_f1: float,
    best_val_acc: float,
    epochs_no_improve: int,
    history: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> None:
    """Save full classification checkpoint for evaluation and resume."""
    ensure_dir(path.parent)
    torch.save(
        {
            "model_key": model_key,
            "backbone_name": model.backbone_name,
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


def run_smoke_test(
    model_key: str,
    cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    device: torch.device,
    project_root: Path,
    logger: Any,
) -> None:
    """Verify forward pass, class-weighted CE loss, backprop, weight update, and checkpoint roundtrip."""
    smoke_cfg = dict(cfg)
    smoke_cfg["data"] = dict(cfg["data"])
    smoke_cfg["data"]["batch_size"] = min(4, int(model_cfg.get("batch_size", 16)))

    loaders = build_dataloaders(smoke_cfg, task="classification", project_root=project_root)
    class_names = list(cfg["data"]["class_names"])
    num_classes = len(class_names)

    model = build_baseline_model(
        model_key=model_key,
        num_classes=num_classes,
        pretrained=bool(model_cfg.get("pretrained", True)),
        drop_rate=float(model_cfg.get("drop_rate", 0.25)),
        drop_path_rate=float(model_cfg.get("drop_path_rate", 0.1)),
    ).to(device)

    cls_cfg = cfg["classification_baselines"]
    train_df = loaders["train"].dataset.df
    weights = (
        compute_class_weights(train_df, num_classes=num_classes).to(device)
        if cls_cfg.get("class_weighted_loss", True)
        else None
    )
    criterion = nn.CrossEntropyLoss(
        weight=weights,
        label_smoothing=float(cls_cfg.get("label_smoothing", 0.05)),
    )
    param_groups = model.get_parameter_groups(
        base_lr=float(model_cfg.get("learning_rate", 5e-4)),
        backbone_lr_multiplier=float(model_cfg.get("backbone_lr_multiplier", 0.25)),
        weight_decay=float(model_cfg.get("weight_decay", 1e-4)),
    )
    optimizer = AdamW(param_groups)
    scheduler = build_cls_scheduler(optimizer, model_cfg)

    head_linear = model.classifier[-1]
    before_w = head_linear.weight.detach().clone()

    train_m = run_cls_epoch(
        model=model,
        loader=loaders["train"],
        criterion=criterion,
        device=device,
        class_names=class_names,
        optimizer=optimizer,
        grad_clip_norm=float(cls_cfg.get("grad_clip_norm", 1.0)),
        max_batches=2,
    )
    weight_delta = float(torch.norm(head_linear.weight.detach() - before_w).item())
    if weight_delta <= 0.0:
        raise RuntimeError(f"Smoke test failed for {model_key}: optimizer did not update head weights.")

    val_m = run_cls_epoch(
        model=model,
        loader=loaders["val"],
        criterion=criterion,
        device=device,
        class_names=class_names,
        optimizer=None,
        max_batches=2,
    )

    smoke_ckpt = project_root / cfg["paths"]["checkpoints"] / f"{model_key}_smoke_test.pt"
    save_cls_checkpoint(
        path=smoke_ckpt,
        model_key=model_key,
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
        "Smoke test PASSED [%s | %s] | hub=%s | weight_delta=%.6f train_loss=%.4f val_loss=%.4f val_acc=%.4f",
        model_key,
        model.backbone_name,
        model.pretrained_cfg.get("hf_hub_id", "unknown"),
        weight_delta,
        train_m["loss"],
        val_m["loss"],
        val_m["accuracy"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train classification baseline on MMOTU OTU_2d.")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["efficientnet_b0", "vit_small"],
        help="Baseline architecture key from config.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config.")
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override head learning rate.")
    parser.add_argument("--smoke-test", action="store_true", help="Run 2-batch smoke test only.")
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint path to resume training.")
    args = parser.parse_args()

    project_root = get_project_root()
    cfg = load_config(args.config)
    cls_cfg = cfg["classification_baselines"]
    model_cfg = dict(cls_cfg["models"][args.model])

    if args.epochs is not None:
        model_cfg["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        model_cfg["batch_size"] = int(args.batch_size)
    if args.lr is not None:
        model_cfg["learning_rate"] = float(args.lr)

    run_cfg = dict(cfg)
    run_cfg["data"] = dict(cfg["data"])
    run_cfg["data"]["batch_size"] = int(model_cfg.get("batch_size", cfg["data"]["batch_size"]))

    seed = int(cfg["project"]["seed"])
    set_seed(seed, deterministic=bool(cfg["project"].get("deterministic", True)))
    device_info = inspect_device(
        preferred=str(cfg["device"].get("preferred", "auto")),
        cpu_threads=cfg["device"].get("cpu_threads"),
    )
    device = device_info.device

    logger = setup_logger(
        f"train_{args.model}",
        log_dir=project_root / cfg["paths"]["logs"],
        log_file=f"{args.model}_training.log",
        level=str(cfg["logging"].get("level", "INFO")),
    )
    log_environment_summary(logger, device_info)

    if args.smoke_test:
        run_smoke_test(args.model, run_cfg, model_cfg, device, project_root, logger)
        return

    loaders = build_dataloaders(run_cfg, task="classification", project_root=project_root)
    class_names = list(run_cfg["data"]["class_names"])
    num_classes = len(class_names)

    model = build_baseline_model(
        model_key=args.model,
        num_classes=num_classes,
        pretrained=bool(model_cfg.get("pretrained", True)),
        drop_rate=float(model_cfg.get("drop_rate", 0.25)),
        drop_path_rate=float(model_cfg.get("drop_path_rate", 0.1)),
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Initialized %s (%s) | params=%s trainable=%s | pretrained=%s | source=%s",
        args.model,
        model.backbone_name,
        f"{total_params:,}",
        f"{trainable_params:,}",
        model_cfg.get("pretrained", True),
        model.pretrained_cfg.get("hf_hub_id", model.pretrained_cfg.get("url", "local")),
    )

    train_df = loaders["train"].dataset.df
    class_weights = (
        compute_class_weights(train_df, num_classes=num_classes).to(device)
        if cls_cfg.get("class_weighted_loss", True)
        else None
    )
    if class_weights is not None:
        logger.info("Using train-derived class weights: %s", [round(float(w), 3) for w in class_weights])

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=float(cls_cfg.get("label_smoothing", 0.05)),
    )
    param_groups = model.get_parameter_groups(
        base_lr=float(model_cfg.get("learning_rate", 5e-4)),
        backbone_lr_multiplier=float(model_cfg.get("backbone_lr_multiplier", 0.25)),
        weight_decay=float(model_cfg.get("weight_decay", 1e-4)),
    )
    optimizer = AdamW(param_groups)
    scheduler = build_cls_scheduler(optimizer, model_cfg)

    start_epoch = 1
    best_val_f1 = -1.0
    best_val_acc = 0.0
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []

    ckpt_dir = ensure_dir(project_root / cfg["paths"]["checkpoints"])
    best_ckpt_path = ckpt_dir / f"{args.model}_best.pt"
    last_ckpt_path = ckpt_dir / f"{args.model}_last.pt"
    save_json(
        {
            "model_key": args.model,
            "backbone_name": model.backbone_name,
            "pretrained_cfg": {
                k: v for k, v in model.pretrained_cfg.items() if isinstance(v, (str, int, float, bool, list, tuple))
            },
            "model_cfg": model_cfg,
            "classification_baselines": {
                "class_weighted_loss": cls_cfg.get("class_weighted_loss", True),
                "label_smoothing": cls_cfg.get("label_smoothing", 0.05),
                "grad_clip_norm": cls_cfg.get("grad_clip_norm", 1.0),
            },
            "data_cfg": run_cfg["data"],
        },
        ckpt_dir / f"{args.model}_config.json",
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
        logger.info("Resumed %s from %s at epoch %d (best_val_f1=%.4f)", args.model, resume_path, start_epoch, best_val_f1)

    max_epochs = int(model_cfg.get("epochs", 25))
    patience = int(model_cfg.get("early_stopping_patience", 7))
    grad_clip = float(cls_cfg.get("grad_clip_norm", 1.0))
    sched_name = str(model_cfg.get("scheduler", "cosine")).strip().lower()
    tables_dir = ensure_dir(project_root / cfg["paths"]["results_tables"])

    for epoch in range(start_epoch, max_epochs + 1):
        t0 = time.perf_counter()
        train_m = run_cls_epoch(
            model=model,
            loader=loaders["train"],
            criterion=criterion,
            device=device,
            class_names=class_names,
            optimizer=optimizer,
            grad_clip_norm=grad_clip,
            logger=logger,
            phase=f"{args.model} Ep {epoch:02d}",
        )
        val_m = run_cls_epoch(
            model=model,
            loader=loaders["val"],
            criterion=criterion,
            device=device,
            class_names=class_names,
            optimizer=None,
        )
        epoch_sec = time.perf_counter() - t0
        head_lr = float(optimizer.param_groups[2]["lr"])
        bb_lr = float(optimizer.param_groups[0]["lr"])

        if sched_name == "reduce_on_plateau":
            scheduler.step(val_m["f1_macro"])
        else:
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
        }
        history.append(row)

        improved = val_m["f1_macro"] > best_val_f1
        if improved:
            best_val_f1 = val_m["f1_macro"]
            best_val_acc = val_m["accuracy"]
            epochs_no_improve = 0
            save_cls_checkpoint(
                path=best_ckpt_path,
                model_key=args.model,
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

        save_cls_checkpoint(
            path=last_ckpt_path,
            model_key=args.model,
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
        pd.DataFrame(history).to_csv(tables_dir / f"{args.model}_history.csv", index=False)
        save_json(history, tables_dir / f"{args.model}_history.json")

        logger.info(
            "Epoch %02d/%02d (%.1fs) | lr=(%.1e/%.1e) | train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f val_f1=%.4f val_auc=%.4f%s",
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
            " [BEST]" if improved else "",
        )

        if epochs_no_improve >= patience:
            logger.info("Early stopping triggered after %d epochs without validation Macro-F1 improvement.", patience)
            break

    logger.info(
        "Training complete for %s | best_val_f1=%.4f | best_val_acc=%.4f | checkpoint=%s",
        args.model,
        best_val_f1,
        best_val_acc,
        best_ckpt_path,
    )


if __name__ == "__main__":
    main()

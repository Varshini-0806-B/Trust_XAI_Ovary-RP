"""Generate Grad-CAM++, ViT Attention, and SHAP visualizations on real test samples."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from explainability.grad_cam_pp import (
    SegGuidedGradCAMPlusPlus,
    denormalize_image,
    overlay_heatmap,
)
from explainability.shap_explainer import SegGuidedSHAPExplainer
from explainability.vit_attention import ViTAttentionExtractor
from models.seg_guided_hybrid import build_seg_guided_hybrid_model
from preprocessing.seg_guided_dataset import SegGuidedMMOTUDataset
from utils import (
    ensure_dir,
    get_project_root,
    inspect_device,
    load_config,
    save_json,
    set_seed,
    setup_logger,
)


def _select_diverse_indices(dataset: SegGuidedMMOTUDataset, count: int = 4) -> list[int]:
    """Select one sample per distinct class for diverse visual explanation."""
    seen_classes: set[int] = set()
    indices: list[int] = []
    for idx in range(len(dataset)):
        item = dataset[idx]
        lbl = int(item["label"])
        if lbl not in seen_classes:
            seen_classes.add(lbl)
            indices.append(idx)
            if len(indices) >= count:
                break
    return indices


def run_explainability(
    config_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    num_samples: int = 4,
    shap_max_evals: int = 64,
) -> dict[str, Any]:
    """Run Grad-CAM++, ViT Attention Rollout, and SHAP on test images."""
    root = get_project_root()
    cfg = load_config(config_path)
    set_seed(int(cfg["project"]["seed"]))

    log_dir = ensure_dir(root / cfg["paths"]["logs"])
    logger = setup_logger(
        "explainability",
        log_file=log_dir / "explainability.log",
        level=cfg["logging"]["level"],
    )

    device_info = inspect_device(
        preferred=str(cfg["device"]["preferred"]),
        cpu_threads=cfg["device"].get("cpu_threads"),
    )
    device = device_info.device

    ckpt_file = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else root / cfg["paths"]["checkpoints"] / "seg_guided_hybrid_best.pt"
    )
    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
    model_cfg = ckpt.get("config", cfg)
    model = build_seg_guided_hybrid_model(model_cfg, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    logger.info("Loaded model %s (epoch=%s) on %s", ckpt_file, ckpt.get("epoch"), device)

    class_names = list(model_cfg["data"]["class_names"])
    test_csv = root / "dataset" / "splits" / "otu2d_test_with_pred_masks.csv"
    test_ds = SegGuidedMMOTUDataset(
        split_source=test_csv,
        data_cfg=model_cfg["data"],
        tumor_focus_cfg=model_cfg.get("tumor_focus", cfg.get("tumor_focus")),
        split="test",
        project_root=root,
        return_metadata=True,
        verify_files=True,
    )

    selected_indices = _select_diverse_indices(test_ds, count=num_samples)
    logger.info("Selected %d diverse test indices: %s", len(selected_indices), selected_indices)

    gradcam = SegGuidedGradCAMPlusPlus(model)
    vit_attn = ViTAttentionExtractor(model)
    shap_exp = SegGuidedSHAPExplainer(
        model=model,
        device=device,
        class_names=class_names,
        max_evals=shap_max_evals,
        batch_size=16,
    )

    figs_dir = ensure_dir(root / cfg["paths"]["results_figures"])
    tables_dir = ensure_dir(root / cfg["paths"]["results_tables"])

    records: list[dict[str, Any]] = []

    # Prepare 3 grids: Grad-CAM++, ViT Attention, SHAP
    n = len(selected_indices)
    fig_cam, axes_cam = plt.subplots(n, 4, figsize=(16, 3.8 * n))
    fig_vit, axes_vit = plt.subplots(n, 4, figsize=(16, 3.8 * n))
    fig_shap, axes_shap = plt.subplots(n, 3, figsize=(12.5, 3.8 * n))
    if n == 1:
        axes_cam = np.expand_dims(axes_cam, axis=0)
        axes_vit = np.expand_dims(axes_vit, axis=0)
        axes_shap = np.expand_dims(axes_shap, axis=0)

    t0 = time.perf_counter()
    for row, idx in enumerate(selected_indices):
        sample = test_ds[idx]
        orig_t = sample["orig_image"].unsqueeze(0).to(device)
        tumor_t = sample["tumor_image"].unsqueeze(0).to(device)
        true_idx = int(sample["label"])
        true_name = class_names[true_idx]
        sample_id = str(sample.get("sample_id", idx))

        orig_rgb = denormalize_image(sample["orig_image"])

        # 1. Grad-CAM++
        cam_res = gradcam.explain(orig_t, tumor_t)
        pred_idx = cam_res["pred_class"]
        pred_name = class_names[pred_idx]
        conf = cam_res["confidence"]
        orig_overlay = overlay_heatmap(orig_rgb, cam_res["orig_cam"], alpha=0.45)

        axes_cam[row, 0].imshow(orig_rgb)
        axes_cam[row, 0].set_title(f"ID {sample_id}\nTrue: {true_name}", fontsize=9)
        axes_cam[row, 1].imshow(cam_res["orig_cam"], cmap="jet")
        axes_cam[row, 1].set_title("Grad-CAM++ Heatmap (Orig)", fontsize=9)
        axes_cam[row, 2].imshow(orig_overlay)
        axes_cam[row, 2].set_title(f"Overlay\nPred: {pred_name} ({conf:.2f})", fontsize=9)
        tumor_cam_map = cam_res["tumor_cam"] if cam_res["tumor_cam"] is not None else cam_res["orig_cam"]
        axes_cam[row, 3].imshow(tumor_cam_map, cmap="jet")
        axes_cam[row, 3].set_title("Grad-CAM++ (Tumor Stream)", fontsize=9)
        for c in range(4):
            axes_cam[row, c].axis("off")

        # 2. ViT Attention Rollout + Cross-Attention
        vit_res = vit_attn.explain(orig_t, tumor_t)
        rollout_overlay = overlay_heatmap(orig_rgb, vit_res["rollout_map"], alpha=0.45)
        cross_map = (
            vit_res["vit_to_tumor_map"]
            if vit_res["vit_to_tumor_map"] is not None
            else vit_res["rollout_map"]
        )
        cross_overlay = overlay_heatmap(orig_rgb, cross_map, alpha=0.45)
        sw = vit_res["stream_weights"]

        axes_vit[row, 0].imshow(orig_rgb)
        axes_vit[row, 0].set_title(f"ID {sample_id}\nPred: {pred_name} ({conf:.2f})", fontsize=9)
        axes_vit[row, 1].imshow(vit_res["rollout_map"], cmap="inferno")
        axes_vit[row, 1].set_title("ViT Attention Rollout (12L)", fontsize=9)
        axes_vit[row, 2].imshow(rollout_overlay)
        axes_vit[row, 2].set_title("ViT Rollout Overlay", fontsize=9)
        axes_vit[row, 3].imshow(cross_overlay)
        axes_vit[row, 3].set_title(
            f"ViT->Tumor Cross-Attn\nGate [O:{sw[0]:.2f}, T:{sw[1]:.2f}, V:{sw[2]:.2f}]",
            fontsize=8.5,
        )
        for c in range(4):
            axes_vit[row, c].axis("off")

        # 3. SHAP (PartitionExplainer)
        shap_res = shap_exp.explain(orig_rgb, tumor_t, target_class=pred_idx)
        signed = shap_res["signed_shap_map"]
        vmax = float(np.percentile(np.abs(signed), 99)) + 1e-8
        shap_overlay = overlay_heatmap(orig_rgb, shap_res["abs_shap_norm"], alpha=0.45)

        axes_shap[row, 0].imshow(orig_rgb)
        axes_shap[row, 0].set_title(f"ID {sample_id}\nTrue: {true_name}", fontsize=9)
        axes_shap[row, 1].imshow(signed, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes_shap[row, 1].set_title(f"SHAP Signed (max_evals={shap_max_evals})", fontsize=9)
        axes_shap[row, 2].imshow(shap_overlay)
        axes_shap[row, 2].set_title(f"|SHAP| Overlay\nPred: {pred_name} ({conf:.2f})", fontsize=9)
        for c in range(3):
            axes_shap[row, c].axis("off")

        records.append(
            {
                "sample_id": sample_id,
                "dataset_index": idx,
                "true_class": true_name,
                "pred_class": pred_name,
                "confidence": round(conf, 4),
                "correct": bool(pred_idx == true_idx),
                "stream_weights": {
                    "cnn_orig": round(float(sw[0]), 4),
                    "cnn_tumor": round(float(sw[1]), 4),
                    "vit_global": round(float(sw[2]), 4),
                },
                "vit_layers": vit_res["num_vit_layers"],
                "shap_max_evals": shap_max_evals,
            }
        )
        logger.info("Explained sample %s (%s -> %s, conf=%.3f)", sample_id, true_name, pred_name, conf)

    elapsed = time.perf_counter() - t0
    fig_cam.tight_layout()
    fig_cam.savefig(figs_dir / "xai_gradcam_pp_grid.png", dpi=180, bbox_inches="tight")
    plt.close(fig_cam)

    fig_vit.tight_layout()
    fig_vit.savefig(figs_dir / "xai_vit_attention_grid.png", dpi=180, bbox_inches="tight")
    plt.close(fig_vit)

    fig_shap.tight_layout()
    fig_shap.savefig(figs_dir / "xai_shap_grid.png", dpi=180, bbox_inches="tight")
    plt.close(fig_shap)

    summary = {
        "checkpoint": str(ckpt_file.relative_to(root)),
        "num_samples_explained": len(records),
        "elapsed_seconds": round(elapsed, 2),
        "shap_method": "PartitionExplainer (blur(16,16) masker)",
        "shap_max_evals": shap_max_evals,
        "samples": records,
    }
    save_json(summary, tables_dir / "xai_explainability_summary.json")
    logger.info("Saved XAI figures and summary in %.2fs", elapsed)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Grad-CAM++, ViT Attention, and SHAP.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--shap-max-evals", type=int, default=64)
    args = parser.parse_args()
    run_explainability(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        num_samples=args.num_samples,
        shap_max_evals=args.shap_max_evals,
    )


if __name__ == "__main__":
    main()

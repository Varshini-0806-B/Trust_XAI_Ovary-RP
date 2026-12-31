# Trust XAI Ovary 2.0

**An Uncertainty-Aware Hybrid CNN-ViT Framework for Explainable Ovarian Tumor Diagnosis**

> **Research & Safety Disclaimer:** This application is a research prototype intended for educational and research purposes. It is not a clinically validated diagnostic system and does not replace professional medical evaluation.

---

## Overview

Trust XAI Ovary 2.0 is a real, end-to-end medical imaging research framework trained and evaluated on the **MMOTU (`OTU_2d`)** ovarian ultrasound dataset (8 tumor classes):

- **Lesion Segmentation (`AttentionUNet`):** Attention-gated U-Net trained with Dice + BCE loss (`checkpoints/attention_unet_best.pt`).
- **Classification Baselines & Hybrid Models:**
  - `EfficientNet-B0` (`checkpoints/efficientnet_b0_best.pt`)
  - `ViT-S/16` (`vit_small_patch16_224`, `checkpoints/vit_small_best.pt`)
  - `Hybrid CNN-ViT` (`checkpoints/hybrid_cnn_vit_best.pt`)
  - **Proposed `Seg-Guided Hybrid CNN-ViT`** (`checkpoints/seg_guided_hybrid_best.pt`): shared-weight `EfficientNet-B0` over original and predicted-mask tumor-focused ultrasound views fused with `ViT-S/16` global context via `SegGuidedTriStreamFusion`.
- **Uncertainty Quantification & Trust Gate:** Monte Carlo Dropout (`T = 20`), validation-fitted Temperature Scaling (`T = 1.1365`), and validation-selected predictive-entropy threshold (`H > 1.2941`) flagging uncertain predictions for expert review.
- **Explainable AI (XAI):** Grad-CAM++, 12-layer ViT Attention Rollout + Cross-Attention, and SHAP `PartitionExplainer`.
- **Interactive Streamlit Dashboard (`application/app.py`):** Displays real saved metrics, runs live in-memory ultrasound analysis without saving patient images, and exports HTML research reports.

---

## Verified Target Environment

- **OS:** Microsoft Windows 11 Home Single Language (64-bit)
- **CPU:** 12th Gen Intel(R) Core(TM) i7-1255U (10 cores, 12 logical processors, `cpu_threads=8`)
- **RAM:** ~15.68 GiB (16 GB)
- **GPU:** Intel(R) Iris(R) Xe Graphics (no NVIDIA GPU / no CUDA)
- **Execution Mode:** CPU (`torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`)
- **Python:** `3.12.10` in isolated `.venv`

---

## Project Structure

```text
Trust_XAI_Ovary_2/
├── dataset/
│   ├── raw/              # Original unmodified MMOTU dataset files
│   ├── processed/        # Curated catalog & metadata
│   └── splits/           # Deterministic 70/15/15 splits + predicted mask manifests
├── preprocessing/        # Image preprocessing, Albumentations, tumor-focus, DataLoaders
├── models/               # AttentionUNet, EfficientNet-B0, ViT-S/16, Hybrid, Seg-Guided Hybrid
├── training/             # Training loops, early stopping, schedulers, checkpoints
├── evaluation/           # Classification, segmentation, and ablation evaluation scripts
├── uncertainty/          # MC Dropout, temperature scaling, ECE/Brier/AURC, trust gate
├── explainability/       # Grad-CAM++, ViT Attention Rollout, SHAP PartitionExplainer
├── application/          # Streamlit dashboard, predictor, data_loader, report_generator
├── checkpoints/          # Saved model weights (.pt) & calibration JSON
├── logs/                 # Training, uncertainty, and XAI logs
├── results/
│   ├── figures/          # ROC, confusion matrices, calibration, risk-coverage, XAI grids
│   ├── tables/           # Evaluation, comparison, and ablation CSV/JSON tables
│   └── predictions/      # Per-sample test predictions and predicted masks
├── reports/              # Dataset, preprocessing, model, uncertainty & final reports
├── config/               # YAML configuration (default.yaml)
├── utils/                # Device selection, logging, reproducibility, I/O helpers
├── tests/                # Unit, integration, XAI, uncertainty & application tests
├── requirements.txt
└── README.md
```

---

## Installation & Verification

Activate the existing virtual environment in PowerShell:

```powershell
& "E:\Research Project 2\Trust_XAI_Ovary_2\.venv\Scripts\Activate.ps1"
```

Or recreate from scratch:

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

Run the full test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```

---

## Running the Streamlit Application

```powershell
.\.venv\Scripts\python.exe -m streamlit run application/app.py
```

The app opens in your browser with 5 navigation pages: **Dashboard**, **Ultrasound Analysis**, **Model Comparison**, **Explainability**, and **About the Project**.

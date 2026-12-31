# Final Project Verification Report — Trust XAI Ovary 2.0

**Project Title:** Trust XAI Ovary 2.0: An Uncertainty-Aware Hybrid CNN-ViT Framework for Explainable Ovarian Tumor Diagnosis  
**Verification Date:** 2026-12-23  
**Environment:** Windows 11, Python `3.12.10` (`.venv`), CPU-only execution (`torch==2.15.0+cpu`, `cpu_threads=8`, seed `42`)

---

## 1. Verification Checklist Summary

| # | Component | Verification Method | Status |
| :---: | :--- | :--- | :---: |
| 1 | Dataset integrity (`MMOTU`) | `results/tables/mmotu_inspection_report.json` (`1,639` total; `1,469` `OTU_2d` images & binary masks) | **VERIFIED** |
| 2 | Data split integrity | `otu2d_train.csv` (`1027`), `otu2d_val.csv` (`221`), `otu2d_test.csv` (`221`) | **VERIFIED** |
| 3 | Zero split / near-duplicate leakage | Disjoint `sample_id` (`overlap=0`) & disjoint `group_id` (`group_overlap=0`) | **VERIFIED** |
| 4 | Preprocessing & mask sync | `tests/test_preprocessing_pipeline.py` (5 passed) | **VERIFIED** |
| 5 | `AttentionUNet` checkpoint | Loaded `checkpoints/attention_unet_best.pt` (Epoch 48, `25.15 MB`) & ran inference | **VERIFIED** |
| 6 | `EfficientNet-B0` checkpoint | Loaded `checkpoints/efficientnet_b0_best.pt` (Epoch 10, `46.45 MB`) & ran inference | **VERIFIED** |
| 7 | `ViT-S/16` checkpoint | Loaded `checkpoints/vit_small_best.pt` (Epoch 14, `248.17 MB`) & ran inference | **VERIFIED** |
| 8 | `Hybrid CNN-ViT` checkpoint | Loaded `checkpoints/hybrid_cnn_vit_best.pt` (Epoch 19, `309.72 MB`) & ran inference | **VERIFIED** |
| 9 | Proposed `Seg-Guided Hybrid` checkpoint | Loaded `checkpoints/seg_guided_hybrid_best.pt` (Epoch 15, `315.78 MB`) & ran inference | **VERIFIED** |
| 10 | Uncertainty module (`MC Dropout`) | `tests/test_uncertainty.py` (5 passed) + `T=20` held-out image run | **VERIFIED** |
| 11 | Calibration parameters | `checkpoints/seg_guided_calibration.json` (`T = 1.136544`, `thr = 1.294051`) | **VERIFIED** |
| 12 | Explainability module | `tests/test_explainability_and_e2e.py` (Grad-CAM++, ViT Rollout, SHAP) | **VERIFIED** |
| 13 | Streamlit application | `AppTest` navigation across all 5 pages + live `streamlit run` (`HTTP 200`) | **VERIFIED** |
| 14 | HTML report generation | Generated `494,686`-byte standalone HTML report with base64 plots & disclaimer | **VERIFIED** |
| 15 | Full test suite | `pytest tests -v`: **40 passed in 42.49s** | **VERIFIED** |
| 16 | Evaluation & reproducibility | `python -m evaluation.compile_final_comparison` executed cleanly (`exit 0`) | **VERIFIED** |

---

## 2. Held-Out Test Image End-to-End Trace

Executed the complete application workflow (`validate_uploaded_image` -> `AttentionUNet` segmentation -> tumor-focus representation -> `SegGuidedHybridCNNViT` MC Dropout `T=20` + Temperature Scaling -> Trust Gate -> Grad-CAM++ + ViT Attention + SHAP -> HTML Report) on an untouched held-out test image not present in train or validation splits:

- **Sample ID:** `8` ([`dataset/raw/MMOTU/OTU_2d/images/8.JPG`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/dataset/raw/MMOTU/OTU_2d/images/8.JPG))
- **Ground Truth Label:** `Chocolate_Cyst`
- **Predicted Tumor Mask FG Ratio:** `0.1751` (`17.51%` of frame)
- **Predicted Class:** `Chocolate_Cyst` (Correct)
- **Calibrated Confidence:** `0.8275` (`82.75%`)
- **Predictive Entropy:** `0.7738` (below validation threshold `1.2941` -> `uncertainty_flagged = False`)
- **Generated HTML Report:** `494,686` bytes containing disclaimer, probabilities, uncertainty metrics, segmentation overlay, Grad-CAM++, ViT rollout, and SHAP visualizations.

---

## 3. Actual Dataset, Training & Evaluation Summary

### 3.1 Dataset (`MMOTU / OTU_2d`)
- **Total Images:** `1,639` across MMOTU subsets; `1,469` images and `1,469` binary segmentation masks in `OTU_2d` across 8 classes.
- **Splits:** Train `1,027` (70%), Validation `221` (15%), Test `221` (15%), grouped by perceptual dHash (`group_id`) with zero sample or group overlap.

### 3.2 Models & Checkpoint Locations
- [`checkpoints/attention_unet_best.pt`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/checkpoints/attention_unet_best.pt) (Epoch 48, `25.15 MB`)
- [`checkpoints/efficientnet_b0_best.pt`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/checkpoints/efficientnet_b0_best.pt) (Epoch 10, `46.45 MB`)
- [`checkpoints/vit_small_best.pt`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/checkpoints/vit_small_best.pt) (Epoch 14, `248.17 MB`)
- [`checkpoints/hybrid_cnn_vit_best.pt`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/checkpoints/hybrid_cnn_vit_best.pt) (Epoch 19, `309.72 MB`)
- [`checkpoints/seg_guided_hybrid_best.pt`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/checkpoints/seg_guided_hybrid_best.pt) (Epoch 15, `315.78 MB`)
- [`checkpoints/seg_guided_calibration.json`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/checkpoints/seg_guided_calibration.json) (`T = 1.136544`, `entropy_threshold = 1.294051`)

### 3.3 Actual Test Set Results (`n = 221`)
- **Segmentation (`AttentionUNet`):** Mean Dice `0.8078 ± 0.1949`, Mean IoU `0.7138 ± 0.2251`, Precision `0.8189`, Recall `0.8596`, Specificity `0.9790`.
- **Classification & Reliability:**
  - `EfficientNet-B0`: Accuracy `0.6968`, Macro-F1 `0.5980`, Macro-AUC `0.8835`, ECE `0.1017`, Brier **`0.4641`**
  - `ViT-S/16`: Accuracy `0.6561`, Macro-F1 `0.5881`, Macro-AUC **`0.9045`**, ECE **`0.0814`**, Brier `0.4946`
  - `Hybrid CNN-ViT`: Accuracy **`0.7014`**, Macro-F1 **`0.6142`**, Macro-AUC `0.8737`, ECE `0.1045`, Brier `0.4672`
  - `Seg-Guided Hybrid CNN-ViT`: Accuracy `0.6516`, Macro-Precision **`0.6422`**, Macro-F1 `0.5833`, Macro-AUC `0.8699`, ECE `0.0985`, Brier `0.5216`
- **Uncertainty & Trust Gate (`Seg-Guided Hybrid`, `T_mc = 20`, Temp `1.1365`):**
  - Full-test calibrated accuracy `0.6561`, ECE `0.1165`, Brier `0.5178`, NLL `1.1504`, AURC `0.2074`.
  - **Trust Gate (`H <= 1.2941`):** Selective accuracy **`0.7559`** at `57.47%` coverage (`127/221` accepted); `94/221` flagged (`47.87%` error rate) with `"Prediction uncertainty is elevated. Expert review is recommended."`

---

## 4. Application Status & Test Results

- **Streamlit Dashboard (`application/app.py`):** Verified via `streamlit.testing.v1.AppTest` across all 5 navigation pages (`Dashboard`, `Ultrasound Analysis`, `Model Comparison`, `Explainability`, `About the Project`) and live HTTP server probe (`STREAMLIT_HTTP_STATUS: 200`).
- **Automated Test Suite:** `.venv\Scripts\python.exe -m pytest tests -v` — **40 passed, 0 failed in 42.49s**.

---

## 5. Limitations & Remaining Tasks

### Limitations
1. **CPU-Only Execution:** No CUDA GPU was available; SHAP (`PartitionExplainer`) uses bounded `max_evals` on CPU, producing coarse superpixel blocks.
2. **Segmentation-Guided Accuracy Tradeoff:** Predicted mask errors (`Dice = 0.8078`) and heavy reliance on the tumor-focused stream reduced full-set top-1 accuracy (`0.6516`) relative to the unguided Hybrid (`0.7014`), while improving macro-precision (`0.6422`) and enabling `75.59%` selective accuracy via the trust gate.
3. **Dataset Scope:** MMOTU lacks patient identifiers (mitigated via dHash grouping). This is a research prototype, **not** a clinically validated diagnostic system.

### Remaining Tasks (Outside Current Scope)
- External multi-center clinical validation with patient-level IDs before any clinical deployment.

---

## 6. Reproducibility Instructions

```powershell
cd "E:\Research Project 2\Trust_XAI_Ovary_2"
.\.venv\Scripts\python.exe -m evaluation.compile_final_comparison
.\.venv\Scripts\python.exe -m pytest tests -v
.\.venv\Scripts\python.exe -m streamlit run application/app.py
```

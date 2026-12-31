# Final Evaluation Report — Trust XAI Ovary 2.0

**Project Title:** Trust XAI Ovary 2.0: An Uncertainty-Aware Hybrid CNN-ViT Framework for Explainable Ovarian Tumor Diagnosis  
**Dataset:** MMOTU (`OTU_2d`, 8 ovarian tumor classes, 224×224 RGB ultrasound)  
**Hardware / Environment:** Windows 11, CPU execution (`torch` CPU, `cpu_threads=8`, seed `42`)

---

## 1. Methodology & System Architecture

1. **Lesion Segmentation (`AttentionUNet`):** Encoder-decoder with attention-gated skip connections trained with combined Dice + Binary Cross-Entropy loss on `OTU_2d` ground-truth masks ([`checkpoints/attention_unet_best.pt`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/checkpoints/attention_unet_best.pt), Epoch 48).
2. **Classification Baselines & Hybrid Models:**
   - **EfficientNet-B0 (CNN-only):** Pretrained `efficientnet_b0` with 8-class head ([`checkpoints/efficientnet_b0_best.pt`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/checkpoints/efficientnet_b0_best.pt), Epoch 10).
   - **ViT-S/16 (ViT-only):** Pretrained `vit_small_patch16_224` (`vit_small_patch16_224` selected as CPU-tractable ViT) with 8-class head ([`checkpoints/vit_small_best.pt`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/checkpoints/vit_small_best.pt), Epoch 14).
   - **Hybrid CNN-ViT:** Dual-branch `efficientnet_b0` + `vit_small_patch16_224` with attention-based feature fusion ([`checkpoints/hybrid_cnn_vit_best.pt`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/checkpoints/hybrid_cnn_vit_best.pt), Epoch 19).
   - **Proposed Segmentation-Guided Hybrid CNN-ViT (`SegGuidedHybridCNNViT`):** Shared-weight `efficientnet_b0` encoding both the original ultrasound image (`I_orig`) and the tumor-focused representation (`I_tumor`, constructed exclusively from **predicted** Attention U-Net masks), fused with `vit_small_patch16_224` global context tokens via `SegGuidedTriStreamFusion` and an MC-Dropout classifier head ([`checkpoints/seg_guided_hybrid_best.pt`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/checkpoints/seg_guided_hybrid_best.pt), Epoch 15).
3. **Uncertainty & Trust Calibration:**
   - **Monte Carlo Dropout (`T = 20`):** Stochastic forward passes with `Dropout` (`p = 0.3`) active in fusion/head layers and normalization layers kept in `.eval()` mode ([`uncertainty/mc_dropout.py`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/uncertainty/mc_dropout.py)).
   - **Temperature Scaling:** Fitted strictly on validation MC logits (`T = 1.136544`).
   - **Trust Mechanism:** Validation-selected predictive-entropy threshold (`H > 1.294051`, maximizing Youden's $J$ with `min_coverage >= 0.50`) flags high-uncertainty predictions with: `"Prediction uncertainty is elevated. Expert review is recommended."`
4. **Explainable AI (XAI):**
   - **Grad-CAM++** ([`explainability/grad_cam_pp.py`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/explainability/grad_cam_pp.py)) targeting `cnn_backbone.conv_head` for both original and tumor-focused streams.
   - **ViT Attention Rollout & Cross-Attention** ([`explainability/vit_attention.py`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/explainability/vit_attention.py)) across all 12 ViT self-attention layers plus `vit_to_tumor_attn` and learned tri-stream gate weights.
   - **SHAP** ([`explainability/shap_explainer.py`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/explainability/shap_explainer.py)) via `shap.PartitionExplainer` with a `blur(16,16)` masker and `max_evals = 64` budget.

---

## 2. Dataset & Train / Validation / Test Protocol

- **Dataset:** MMOTU `OTU_2d` (8 classes: `Chocolate_Cyst`, `Serous_Cystadenoma`, `Teratoma`, `Theca_Cell_Tumor`, `Simple_Cyst`, `Normal_Ovary`, `Mucinous_Cystadenoma`, `High_Grade_Serous_Cystadenoma`).
- **Splits:** 70% Train / 15% Validation (`n = 221`) / 15% Test (`n = 221`), stratified by class with perceptual dHash near-duplicate grouping to prevent leakage.
- **Strict Protocol:** Test images and test ground-truth masks were **never** used for model selection, temperature fitting, uncertainty threshold selection, or test-time tumor-focus cropping (all test-time tumor-focused views use predicted Attention U-Net masks).

---

## 3. Complete Model Evaluation & Final Comparison

### 3.1 Classification & Reliability Comparison (Untouched Test Set, `n = 221`)

Source: [`results/tables/final_classification_reliability_comparison.csv`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/tables/final_classification_reliability_comparison.csv) & [`results/tables/final_complete_evaluation.json`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/tables/final_complete_evaluation.json).

| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | ROC-AUC (Macro) | ECE (15 bins) | Brier Score | NLL | AURC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **EfficientNet-B0** | 0.6968 | 0.5963 | 0.6042 | 0.5980 | 0.8835 | 0.1017 | **0.4641** | **1.0338** | **0.1803** |
| **ViT-S/16** | 0.6561 | 0.6071 | 0.5954 | 0.5881 | **0.9045** | **0.0814** | 0.4946 | 1.0680 | 0.2202 |
| **Hybrid CNN-ViT** | **0.7014** | 0.6222 | **0.6139** | **0.6142** | 0.8737 | 0.1045 | 0.4672 | 1.0652 | 0.1945 |
| **Seg-Guided Hybrid CNN-ViT** | 0.6516 | **0.6422** | 0.5711 | 0.5833 | 0.8699 | 0.0985 | 0.5216 | 1.1598 | 0.2061 |

### 3.2 Segmentation Evaluation (Attention U-Net Test Set, `n = 221`)

Source: [`results/tables/segmentation_test_metrics.json`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/tables/segmentation_test_metrics.json).

| Model | Mean Dice | Mean IoU | Precision | Recall | Specificity | Global Dice | Global IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Attention U-Net** (Epoch 48) | **0.8078** ($\pm 0.1949$) | **0.7138** ($\pm 0.2251$) | 0.8189 | 0.8596 | 0.9790 | 0.8688 | 0.7681 |

### 3.3 Uncertainty, Calibration & Trust Gate Evaluation (`Seg-Guided Hybrid`)

Source: [`results/tables/uncertainty_calibration_metrics.json`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/tables/uncertainty_calibration_metrics.json).

- **Validation (`n = 221`, Temp `T = 1.1365`):** ECE improved `0.0842 -> 0.0687`, NLL improved `1.2152 -> 1.2067`, Brier improved `0.5221 -> 0.5220`.
- **Test (`n = 221`, Temp `T = 1.1365`):** NLL improved `1.1519 -> 1.1504`, Brier improved `0.5181 -> 0.5178`, AURC improved `0.2076 -> 0.2074`; 15-bin ECE shifted `0.1119 -> 0.1165`.
- **Trust Gate (`H > 1.294051`):** Accepted `127 / 221` (`57.47%` coverage) with **75.59% selective accuracy** (`+9.98` percentage points over `65.61%` full-test MC accuracy) and flagged `94 / 221` (`42.53%`) cases with a **47.87% error rate** for expert review.

---

## 4. Ablation Studies

Source: [`results/tables/final_ablation_study.csv`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/tables/final_ablation_study.csv) & [`results/figures/final_ablation_comparison.png`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/figures/final_ablation_comparison.png).

| Ablation Stage | Accuracy | Macro-F1 | Macro-AUC | ECE | Brier Score | Key Empirical Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. CNN-only** (`EfficientNet-B0`) | 0.6968 | 0.5980 | 0.8835 | 0.1017 | **0.4641** | Strong local texture baseline & lowest Brier/NLL. |
| **2. ViT-only** (`ViT-S/16`) | 0.6561 | 0.5881 | **0.9045** | **0.0814** | 0.4946 | Highest Macro-AUC & lowest ECE; lower top-1 accuracy. |
| **3. CNN-ViT Hybrid** | **0.7014** | **0.6142** | 0.8737 | 0.1045 | 0.4672 | Best full-set Accuracy and Macro-F1 (+0.46 pp Acc over CNN). |
| **4. Hybrid + Seg Guidance** | 0.6516 | 0.5833 | 0.8699 | 0.0985 | 0.5216 | Highest Macro-Precision (`0.6422`), but sensitive to predicted mask errors. |
| **5a. + MC Dropout & Temp Scaling (Full)** | 0.6561 | 0.5910 | 0.8647 | 0.1165 | 0.5178 | Uncertainty estimation **does not** materially raise full-set accuracy (+1 sample). |
| **5b. + Trust Gate (Selective, Cov=57.5%)** | **0.7559** | — | — | — | — | Enables risk stratification, raising accepted accuracy by **+9.98 pp**. |

---

## 5. Explainable AI (XAI) Findings & Figures

Generated on 4 diverse test images (`IDs 4, 8, 21, 57`) from `checkpoints/seg_guided_hybrid_best.pt` ([`results/tables/xai_explainability_summary.json`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/tables/xai_explainability_summary.json)):

- **Grad-CAM++:** [`results/figures/xai_gradcam_pp_grid.png`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/figures/xai_gradcam_pp_grid.png) — Shows spatial CNN saliency on both the original ultrasound view and the tumor-focused view.
- **ViT Attention Rollout & Cross-Attention:** [`results/figures/xai_vit_attention_grid.png`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/figures/xai_vit_attention_grid.png) — `ViT->Tumor Cross-Attn` localizes lesion interiors (e.g., ID 8 `Chocolate_Cyst`, ID 21 `Mucinous_Cystadenoma`), while learned tri-stream gates show heavy reliance on the tumor CNN stream (`0.96–0.99`).
- **SHAP (`PartitionExplainer`):** [`results/figures/xai_shap_grid.png`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/figures/xai_shap_grid.png) — Highlights positive/negative superpixel contributions under a `blur(16,16)` baseline.
- **Uncertainty & Calibration Plots:**
  - [`results/figures/uncertainty_calibration_curves.png`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/figures/uncertainty_calibration_curves.png)
  - [`results/figures/uncertainty_distributions.png`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/figures/uncertainty_distributions.png)
  - [`results/figures/uncertainty_risk_coverage.png`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/figures/uncertainty_risk_coverage.png)
  - [`results/figures/uncertainty_uncal_vs_cal.png`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/figures/uncertainty_uncal_vs_cal.png)

---

## 6. Limitations & Reproducibility

### 6.1 Limitations
1. **Segmentation-Guidance Sensitivity:** Using predicted Attention U-Net masks (`Dice = 0.8078 ± 0.1949`) plus high tumor-stream gate weight (`0.96–0.99`) degraded overall accuracy (`0.6516`) relative to the unguided Hybrid (`0.7014`) when predicted masks under-segmented or shifted ROI context.
2. **SHAP Computational Cost & Granularity:** On CPU, `shap.PartitionExplainer` with `max_evals = 64` produces coarse hierarchical grid blocks and holds `I_tumor` fixed while perturbing `I_orig`.
3. **Dataset & Clinical Scope:** MMOTU lacks patient identifiers (mitigated via dHash near-duplicate grouping). Calibrated confidence is a statistical score and **not** a standalone clinical probability of disease.

### 6.2 Reproducibility & Verification
```powershell
.\.venv\Scripts\python.exe -m uncertainty.evaluate_uncertainty
.\.venv\Scripts\python.exe -m explainability.run_explainability --num-samples 4 --shap-max-evals 64
.\.venv\Scripts\python.exe -m evaluation.compile_final_comparison
.\.venv\Scripts\python.exe -m pytest tests -v
```
- **Test Verification:** `pytest tests -v` — **36 passed in 41.22s** covering dataset loading, preprocessing, mask alignment, model loading/inference, classification, segmentation, uncertainty, calibration, Grad-CAM++, ViT attention, SHAP, file handling, and end-to-end application prediction ([`application/predictor.py`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/application/predictor.py)).

# Uncertainty Estimation and Confidence Calibration Report

**Project:** Trust XAI Ovary 2.0 — An Uncertainty-Aware Hybrid CNN-ViT Framework for Explainable Ovarian Tumor Diagnosis  
**Model Evaluated:** Proposed Segmentation-Guided Hybrid CNN-ViT (`checkpoints/seg_guided_hybrid_best.pt`, Epoch 15, using predicted Attention U-Net masks)  
**Dataset Splits:** MMOTU (`OTU_2d`) Validation (`n = 221`) and Test (`n = 221`)

---

## 1. Methodology

### 1.1 Monte Carlo (MC) Dropout
- Implemented in [`uncertainty/mc_dropout.py`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/uncertainty/mc_dropout.py).
- During inference, `enable_mc_dropout(model)` keeps the model and all normalization layers (`BatchNorm2d`, `LayerNorm`) in `.eval()` mode while activating `nn.Dropout` layers in the fusion and classifier head (`p = 0.3` across `cnn_view_gate.2`, `stream_gate.2`, `interaction_proj.2`, and classifier layers `0` and `3`).
- Executed `T = 20` stochastic forward passes per sample (`use_backbone_cache=True`, verified mathematically equivalent to `T = 20` full passes within `atol=1e-5` in [`tests/test_uncertainty.py`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/tests/test_uncertainty.py)).
- Computed per-sample statistics across the `T = 20` passes:
  - **Mean Predictive Probability** ($\bar{p}_c$)
  - **Prediction Confidence** ($\max_c \bar{p}_c$)
  - **Predictive Variance** (mean class-wise variance across stochastic passes)
  - **Predictive Entropy** ($H(\bar{p}) = -\sum_c \bar{p}_c \log \bar{p}_c$)
  - **Mutual Information / Epistemic Uncertainty** ($H(\bar{p}) - \mathbb{E}[H(p^{(t)})]$)

### 1.2 Temperature Scaling (Validation-Only Fit)
- Implemented in [`uncertainty/calibration.py`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/uncertainty/calibration.py) (`TemperatureScaler`).
- Fitted a single scalar temperature $T > 0$ using L-BFGS minimizing Negative Log-Likelihood (NLL) **strictly on the validation split (`n = 221`)**. Test data was never used for temperature fitting.
- **Validation-fitted temperature:** `T = 1.136544`.

### 1.3 Trust Mechanism & Reliability Threshold (Validation-Only Selection)
- Selected a predictive-entropy abstention/flagging threshold **strictly on calibrated validation predictions** by maximizing Youden's $J$ statistic ($\text{TPR} - \text{FPR}$ for flagging misclassified samples) subject to `min_coverage >= 0.50`.
- **Validation-selected entropy threshold:** `1.294051` (saved in [`checkpoints/seg_guided_calibration.json`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/checkpoints/seg_guided_calibration.json)).
- When `predictive_entropy > 1.294051`, the trust gate flags the prediction with the exact message:
  > `"Prediction uncertainty is elevated. Expert review is recommended."`

---

## 2. Quantitative Results (Uncalibrated vs. Calibrated)

All metrics are computed from real MC Dropout (`T = 20`) predictions in [`results/tables/uncertainty_calibration_metrics.json`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/tables/uncertainty_calibration_metrics.json) and [`results/tables/uncertainty_calibration_metrics.csv`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/tables/uncertainty_calibration_metrics.csv).

| Split | Mode | Temperature | Accuracy | ECE (15 bins) | Brier Score | NLL | Mean Predictive Entropy | Mean Predictive Variance | AURC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation** (`n=221`) | Uncalibrated | `1.0000` | 0.6471 | 0.0842 | 0.5221 | 1.2152 | 1.0683 | 0.003291 | 0.2107 |
| **Validation** (`n=221`) | Calibrated | `1.1365` | 0.6471 | **0.0687** | **0.5220** | **1.2067** | 1.2059 | 0.002887 | 0.2142 |
| **Test** (`n=221`) | Uncalibrated | `1.0000` | 0.6561 | **0.1119** | 0.5181 | 1.1519 | 1.0644 | 0.003134 | 0.2076 |
| **Test** (`n=221`) | Calibrated | `1.1365` | 0.6561 | 0.1165 | **0.5178** | **1.1504** | 1.2017 | 0.002742 | **0.2074** |

### Key Observations
- On the **validation split**, temperature scaling (`T = 1.1365`) reduced ECE from `0.0842` to `0.0687`, NLL from `1.2152` to `1.2067`, and Brier Score from `0.5221` to `0.5220`.
- On the **untouched test split**, temperature scaling improved NLL (`1.1519 -> 1.1504`), Brier Score (`0.5181 -> 0.5178`), and AURC (`0.2076 -> 0.2074`). Test 15-bin ECE increased slightly (`0.1119 -> 0.1165`) due to finite-sample bin shifts across 15 bins (`n = 221`) and mild under-confidence in mid-confidence bins.

---

## 3. Trust Gate & Risk-Coverage Evaluation

| Split | Threshold (`H > 1.2941`) | Coverage (Accepted) | Accepted Accuracy | Flagged Cases | Error Rate in Flagged Cases | Full-Split Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation** (`n=221`) | `1.294051` | 55.20% (`122/221`) | **77.05%** | 44.80% (`99/221`) | 50.51% | 64.71% |
| **Test** (`n=221`) | `1.294051` | 57.47% (`127/221`) | **75.59%** | 42.53% (`94/221`) | 47.87% | 65.61% |

- Filtering out elevated-uncertainty cases (`H > 1.294051`) improved test accuracy on accepted predictions from **65.61%** (full test set) to **75.59%** (`+9.98` percentage points) while routing `42.53%` of cases with a **47.87% error rate** for expert review.

---

## 4. Visual Artifacts

- **Calibration Curves (Validation & Test Reliability Diagrams):** [`results/figures/uncertainty_calibration_curves.png`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/figures/uncertainty_calibration_curves.png)
- **Uncertainty Distributions (Correct vs. Misclassified Entropy & Variance):** [`results/figures/uncertainty_distributions.png`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/figures/uncertainty_distributions.png)
- **Risk-Coverage & Selective Accuracy Curves:** [`results/figures/uncertainty_risk_coverage.png`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/figures/uncertainty_risk_coverage.png)
- **Uncalibrated vs. Calibrated Metric Comparison:** [`results/figures/uncertainty_uncal_vs_cal.png`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/figures/uncertainty_uncal_vs_cal.png)

---

## 5. Saved Outputs & Verification

- Calibration parameters & trust configuration: [`checkpoints/seg_guided_calibration.json`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/checkpoints/seg_guided_calibration.json)
- Metrics tables: [`results/tables/uncertainty_calibration_metrics.json`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/tables/uncertainty_calibration_metrics.json), [`results/tables/uncertainty_calibration_metrics.csv`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/tables/uncertainty_calibration_metrics.csv), [`results/tables/uncertainty_risk_coverage.csv`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/tables/uncertainty_risk_coverage.csv)
- Per-sample test predictions with uncertainty & trust flags: [`results/predictions/seg_guided_uncertainty_test_predictions.csv`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/predictions/seg_guided_uncertainty_test_predictions.csv)
- Evaluation log: [`logs/uncertainty_evaluation.log`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/logs/uncertainty_evaluation.log)
- Unit & integration tests: `pytest tests -v` — **32 passed** (including all 5 tests in [`tests/test_uncertainty.py`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/tests/test_uncertainty.py) verifying MC Dropout stochasticity, cache equivalence, temperature scaling, calibration metrics, trust flagging, and real checkpoint inference).

---

## 6. Clinical Disclaimer & Limitations

1. **Not a Standalone Clinical Probability:** Calibrated confidence scores reflect statistical uncertainty over the 8 MMOTU tumor classes under the current training distribution and **must not be interpreted as a standalone clinical probability of disease** without prospective clinical validation and external multi-center calibration.
2. **Epistemic Scope:** Because the CNN and ViT backbones have `0.0` dropout rate in their pretrained configurations, MC Dropout captures stochasticity in the fusion and classification head (`p = 0.3`) rather than full backbone weight uncertainty.
3. **Finite-Sample Binning:** With `n = 221` test images across 8 classes and 15 ECE bins, empirical bin counts are small, causing slight ECE sensitivity to binning boundaries.

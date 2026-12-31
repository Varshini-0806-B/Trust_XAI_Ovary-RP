# Classification Baseline Report: EfficientNet-B0 & ViT-S/16

**Project:** Trust XAI Ovary 2.0 — *An Uncertainty-Aware Hybrid CNN-ViT Framework for Explainable Ovarian Tumor Diagnosis*  
**Dataset Cohort:** MMOTU `OTU_2d` Leakage-Safe Splits (`Train: 1,027` / `Val: 221` / `Test: 221`, `8` classes)  
**Models:** [classifiers.py](../models/classifiers.py) | **Trainer:** [train_classification.py](../training/train_classification.py) | **Evaluator:** [evaluate_classification.py](../evaluation/evaluate_classification.py)

---

## 1. Architecture & Pretrained Backbone Selection

Due to CPU-only execution (`12th Gen Intel Core i7-1255U`, `torch==2.15.0+cpu`, no CUDA GPU), `vit_base_patch16_224` (`85.80M` params, `~24.97 min/epoch`) was benchmarked and deferred in favor of **ViT-S/16** (`vit_small_patch16_224`, `21.67M` params, `~5.3 min/epoch`) alongside **EfficientNet-B0** (`4.02M` params). Both models were trained sequentially (never concurrently) using ImageNet-pretrained `timm` weights (`1.0.32`) with replaced 8-class `Dropout(0.25) -> Linear` classification heads.

| Model Key | Exact `timm` Backbone | Pretrained Weight Source (`hf_hub_id`) | Parameters | Head / Backbone LR | Weight Decay | Epochs Run | Best Epoch (Val Macro-F1) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `efficientnet_b0` | `efficientnet_b0` | `timm/efficientnet_b0.ra_in1k` | 4,017,796 | `5e-4` / `1.5e-4` | `1e-4` | 17 (early stop) | **10** |
| `vit_small` | `vit_small_patch16_224` | `timm/vit_small_patch16_224.augreg_in21k_ft_in1k` | 21,668,744 | `3e-4` / `6.0e-5` | `1e-2` | 20 (max/stop) | **14** |

### Shared Training Controls
- **Loss Function:** Class-weighted Cross-Entropy (`label_smoothing=0.05`) using inverse-frequency weights computed strictly on `otu2d_train.csv`: `[0.341, 0.526, 0.342, 1.319, 1.749, 0.430, 1.118, 2.175]`.
- **Optimizer & Scheduler:** `AdamW` with separate backbone vs. head parameter groups and `CosineAnnealingLR` (`min_lr=1e-6`), gradient clipping `1.0`, `batch_size=16`, `seed=42`.
- **Leakage Prevention:** Best checkpoints ([efficientnet_b0_best.pt](../checkpoints/efficientnet_b0_best.pt), [vit_small_best.pt](../checkpoints/vit_small_best.pt)) were selected strictly on validation Macro-F1; `otu2d_test.csv` (`n=221`) was evaluated only once per model after training completed.
- **Smoke Tests:** Both models passed 2-batch smoke tests before full training (`efficientnet_b0` `weight_delta=0.082496`; `vit_small` `weight_delta=0.026065`).

---

## 2. Validation vs. Held-Out Test Performance

> **Note:** Validation metrics below correspond to the best validation checkpoint selected during training; Test metrics come from evaluating that frozen checkpoint on the unseen `n=221` test split.

| Metric | EfficientNet-B0 (Val Ep 10) | EfficientNet-B0 (**Test**) | ViT-S/16 (Val Ep 14) | ViT-S/16 (**Test**) |
| --- | ---: | ---: | ---: | ---: |
| **Accuracy** | 0.6968 | **0.6968** | 0.6923 | **0.6561** |
| **Macro Precision** | 0.6627 | **0.5963** | 0.6286 | **0.6071** |
| **Macro Recall** | 0.6574 | **0.6042** | 0.6247 | **0.5954** |
| **Macro F1-Score** | 0.6553 | **0.5980** | 0.6215 | **0.5881** |
| **Weighted F1-Score** | 0.6984 | **0.7022** | 0.6859 | **0.6542** |
| **Macro ROC-AUC (OvR)** | 0.8813 | **0.8835** | 0.8915 | **0.9045** |
| **Weighted ROC-AUC (OvR)** | — | **0.9142** | — | **0.9127** |

---

## 3. Per-Class Held-Out Test Comparison (`n = 221`)

| Class | Test Support | EfficientNet-B0 F1 | EfficientNet-B0 AUC | ViT-S/16 F1 | ViT-S/16 AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0: Chocolate_Cyst` | 50 | **0.8125** | **0.9506** | 0.7556 | 0.9324 |
| `1: Serous_Cystadenoma` | 33 | **0.6032** | 0.8880 | 0.5373 | **0.8888** |
| `2: Teratoma` | 51 | **0.8713** | **0.9707** | 0.7544 | 0.9358 |
| `3: Theca_Cell_Tumor` | 13 | 0.6154 | 0.8824 | **0.8333** | **0.9741** |
| `4: Simple_Cyst` | 10 | 0.3333 | 0.8550 | **0.4800** | **0.9190** |
| `5: Normal_Ovary` | 40 | **0.6988** | 0.8948 | 0.6216 | **0.8996** |
| `6: Mucinous_Cystadenoma` | 16 | 0.5161 | **0.8604** | **0.5405** | 0.8369 |
| `7: High_Grade_Serous_Cystadenoma` | 8 | **0.3333** | 0.7658 | 0.1818 | **0.8498** |

---

## 4. Key Findings & Motivation for Hybrid CNN-ViT + Uncertainty

1. **Complementary CNN vs. ViT Inductive Biases:** EfficientNet-B0 achieves stronger hard-decision accuracy (`0.6968` vs. `0.6561`) and Macro-F1 (`0.5980` vs. `0.5881`), excelling on texture-rich lesions like `Teratoma` (`F1=0.8713`) and `Chocolate_Cyst` (`F1=0.8125`). Conversely, `ViT-S/16` achieves higher ranking discrimination (**Macro ROC-AUC `0.9045` vs. `0.8835`**) and substantially outperforms EfficientNet-B0 on `Theca_Cell_Tumor` (`F1=0.8333`, `AUC=0.9741`) and `Simple_Cyst` (`F1=0.4800`, `AUC=0.9190`). This complementarity directly supports fusing local CNN features with global ViT self-attention.
2. **Minority-Class & Malignant Sensitivity Challenge:** `High_Grade_Serous_Cystadenoma` (`n=8` test, `n=37` train) remains the hardest class (`F1=0.3333` EfficientNet, `0.1818` ViT), despite high ranking AUC (`0.8498` for ViT).
3. **Overconfident Errors:** Inspection of test predictions ([efficientnet_b0_sample_predictions.png](../results/figures/efficientnet_b0_sample_predictions.png), [vit_small_sample_predictions.png](../results/figures/vit_small_sample_predictions.png)) shows misclassifications occurring at `89.3%–95.4%` softmax confidence, demonstrating why MC Dropout uncertainty quantification and temperature scaling are critical for trustworthy clinical deployment.

---

## 5. Saved Artifacts & Verification

- **Checkpoints & Configs:**
  - EfficientNet-B0: [efficientnet_b0_best.pt](../checkpoints/efficientnet_b0_best.pt), [efficientnet_b0_last.pt](../checkpoints/efficientnet_b0_last.pt), [efficientnet_b0_config.json](../checkpoints/efficientnet_b0_config.json)
  - ViT-S/16: [vit_small_best.pt](../checkpoints/vit_small_best.pt), [vit_small_last.pt](../checkpoints/vit_small_last.pt), [vit_small_config.json](../checkpoints/vit_small_config.json)
- **Logs:** [efficientnet_b0_training.log](../logs/efficientnet_b0_training.log), [vit_small_training.log](../logs/vit_small_training.log)
- **Metrics & Reports:**
  - [efficientnet_b0_history.csv](../results/tables/efficientnet_b0_history.csv), [efficientnet_b0_test_metrics.json](../results/tables/efficientnet_b0_test_metrics.json), [efficientnet_b0_classification_report.txt](../results/tables/efficientnet_b0_classification_report.txt)
  - [vit_small_history.csv](../results/tables/vit_small_history.csv), [vit_small_test_metrics.json](../results/tables/vit_small_test_metrics.json), [vit_small_classification_report.txt](../results/tables/vit_small_classification_report.txt)
- **Test Predictions:** [efficientnet_b0_test_predictions.csv](../results/predictions/efficientnet_b0_test_predictions.csv), [vit_small_test_predictions.csv](../results/predictions/vit_small_test_predictions.csv)
- **Visualizations:**
  - EfficientNet-B0: [efficientnet_b0_training_curves.png](../results/figures/efficientnet_b0_training_curves.png), [efficientnet_b0_confusion_matrix.png](../results/figures/efficientnet_b0_confusion_matrix.png), [efficientnet_b0_roc_curves.png](../results/figures/efficientnet_b0_roc_curves.png), [efficientnet_b0_sample_predictions.png](../results/figures/efficientnet_b0_sample_predictions.png)
  - ViT-S/16: [vit_small_training_curves.png](../results/figures/vit_small_training_curves.png), [vit_small_confusion_matrix.png](../results/figures/vit_small_confusion_matrix.png), [vit_small_roc_curves.png](../results/figures/vit_small_roc_curves.png), [vit_small_sample_predictions.png](../results/figures/vit_small_sample_predictions.png)
- **Verification:** `python -m pytest tests -v` (**20 passed in 15.68s**, including [test_classification_baselines.py](../tests/test_classification_baselines.py)) and standalone single-sample checkpoint inference verified for both models.

# Hybrid CNN-ViT Classification & Three-Way Comparison Report

**Project:** Trust XAI Ovary 2.0 — *An Uncertainty-Aware Hybrid CNN-ViT Framework for Explainable Ovarian Tumor Diagnosis*  
**Dataset Cohort:** MMOTU `OTU_2d` Leakage-Safe Splits (`Train: 1,027` / `Val: 221` / `Test: 221`, `8` classes)  
**Model:** [hybrid_cnn_vit.py](../models/hybrid_cnn_vit.py) | **Trainer:** [train_hybrid.py](../training/train_hybrid.py) | **Evaluator:** [evaluate_hybrid.py](../evaluation/evaluate_hybrid.py)

---

## 1. Hybrid CNN-ViT Architecture (`HybridCNNViT`)

1. **CNN Feature Extraction (`efficientnet_b0`):** Extracts local spatial feature maps `(B, 1280, 7, 7)` via `forward_features`, reshaped into `49` spatial tokens `(B, 49, 1280)` and projected (`Linear -> LayerNorm -> GELU`) to `embed_dim=256` with a learnable 2D spatial positional embedding (`cnn_pos_embed`).
2. **ViT Feature Extraction (`vit_small_patch16_224`):** Extracts `[CLS]` + `196` patch tokens `(B, 197, 384)` via `forward_features` and projects them (`Linear -> LayerNorm -> GELU`) to `embed_dim=256`.
3. **Bidirectional Cross-Attention & Sigmoid Gated Fusion (`CrossAttentionGatedFusion`):**
   - *CNN-to-ViT Cross-Attention:* `49` CNN spatial tokens query the `196` ViT patch tokens (`4` heads), followed by residual LayerNorm and mean pooling (`(B, 256)`).
   - *ViT-to-CNN Cross-Attention:* The ViT `[CLS]` token queries the `49` CNN spatial tokens (`4` heads), followed by residual LayerNorm (`(B, 256)`).
   - *Adaptive Gating & Interaction:* A learned sigmoid gate (`gate_mlp`) blends `gate * cnn_pooled + (1 - gate) * vit_enriched` and combines it with a nonlinear interaction projection (`interaction_proj`).
4. **MC-Dropout-Ready Classifier Head:** `Dropout(0.30) -> Linear(256, 128) -> GELU -> Dropout(0.30) -> Linear(128, 8)`.
5. **Total Parameters:** **`27,003,524`** (all trainable).

---

## 2. Training Configuration & Protocol

- **Pretrained Sources:** `timm/efficientnet_b0.ra_in1k` + `timm/vit_small_patch16_224.augreg_in21k_ft_in1k`
- **Loss:** Class-weighted Cross-Entropy (`label_smoothing=0.05`) using train-only inverse-frequency weights.
- **Optimizer & Differential LRs:** `AdamW` with `base_lr=4e-4` (`weight_decay=1e-3`) on projection/fusion/classifier layers and `backbone_lr_multiplier=0.15` (`6e-5`) on pretrained CNN and ViT backbones.
- **Scheduler:** `2`-epoch linear warmup + `CosineAnnealingLR` (`min_lr=1e-6`) over `20` epochs (`batch_size=16`, `grad_clip_norm=1.0`, `seed=42`).
- **Smoke Test:** Passed 2-batch verification (`head_delta=0.005027`, `fusion_delta=0.054758`) prior to full training.
- **Convergence:** Ran `20` epochs; **Best Epoch `19`** selected strictly by validation Macro-F1 (`best_val_f1=0.5978`, `val_acc=0.6968`, `val_auc=0.8716`, `mean_cnn_gate=0.535`). Test split (`n=221`) was evaluated once after training completed.

---

## 3. Three-Way Comparison: Validation & Held-Out Test (`n = 221`)

| Model | Backbone(s) | Best Ep | Val Acc | Val Macro-F1 | **Test Acc** | **Test Macro-P** | **Test Macro-R** | **Test Macro-F1** | **Test Weighted-F1** | **Test Macro-AUC** | **Test Weighted-AUC** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **EfficientNet-B0** | `efficientnet_b0` | 10 | **0.6968** | **0.6553** | 0.6968 | 0.5963 | 0.6042 | 0.5980 | **0.7022** | 0.8835 | **0.9142** |
| **ViT-S/16** | `vit_small_patch16_224` | 14 | 0.6923 | 0.6215 | 0.6561 | 0.6071 | 0.5954 | 0.5881 | 0.6542 | **0.9045** | 0.9127 |
| **Hybrid CNN-ViT** | `efficientnet_b0 + vit_small_patch16_224` | 19 | **0.6968** | 0.5978 | **0.7014** | **0.6222** | **0.6139** | **0.6142** | 0.6974 | 0.8737 | 0.9099 |

### Per-Class Test F1 and OvR ROC-AUC ([per_class_f1_auc_comparison.csv](../results/tables/per_class_f1_auc_comparison.csv))

| Class | Support | EffNet F1 | ViT F1 | **Hybrid F1** | EffNet AUC | ViT AUC | **Hybrid AUC** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0: Chocolate_Cyst` | 50 | **0.8125** | 0.7556 | 0.7879 | 0.9506 | 0.9324 | **0.9523** |
| `1: Serous_Cystadenoma` | 33 | **0.6032** | 0.5373 | 0.5938 | 0.8880 | 0.8888 | **0.8956** |
| `2: Teratoma` | 51 | **0.8713** | 0.7544 | 0.8381 | **0.9707** | 0.9358 | 0.9653 |
| `3: Theca_Cell_Tumor` | 13 | 0.6154 | **0.8333** | 0.6667 | 0.8824 | **0.9741** | 0.9101 |
| `4: Simple_Cyst` | 10 | 0.3333 | **0.4800** | 0.4762 | 0.8550 | **0.9190** | 0.7374 |
| `5: Normal_Ovary` | 40 | 0.6988 | 0.6216 | **0.7143** | 0.8948 | **0.8996** | 0.8943 |
| `6: Mucinous_Cystadenoma` | 16 | 0.5161 | **0.5405** | 0.4615 | **0.8604** | 0.8369 | 0.8287 |
| `7: High_Grade_Serous_Cystadenoma` | 8 | 0.3333 | 0.1818 | **0.3750** | 0.7658 | **0.8498** | 0.8058 |

---

## 4. Objective Interpretation of Results

1. **Where Hybrid CNN-ViT Leads:** On the held-out test set (`n=221`), `Hybrid CNN-ViT` achieves the highest **Test Accuracy (`0.7014`)**, **Macro Precision (`0.6222`)**, **Macro Recall (`0.6139`)**, and **Macro F1-Score (`0.6142`, `+0.0162` over EfficientNet-B0 and `+0.0261` over ViT-S/16)**. It also yields the top F1 on `Normal_Ovary` (`0.7143`) and the rare malignant class `High_Grade_Serous_Cystadenoma` (`0.3750`), and the top OvR AUC on `Chocolate_Cyst` (`0.9523`) and `Serous_Cystadenoma` (`0.8956`).
2. **Where Baselines Remain Stronger or Competitive:**
   - **ViT-S/16** achieves the highest **Macro ROC-AUC (`0.9045`)** vs. Hybrid (`0.8737`) and EfficientNet-B0 (`0.8835`), largely driven by stronger ranking on minority classes (`Simple_Cyst` AUC `0.9190` vs. Hybrid `0.7374`, `Theca_Cell_Tumor` AUC `0.9741` vs. Hybrid `0.9101`).
   - **EfficientNet-B0** achieved a slightly higher **Validation Macro-F1 (`0.6553`)** and **Test Weighted F1 (`0.7022`)** with `6.7x` fewer parameters (`4.02M` vs. `27.00M`).
   - Because differences on `n=221` are modest (`0.7014` vs. `0.6968` Accuracy, i.e., `1` additional correct sample, and `0.6142` vs. `0.5980` Macro-F1), **these results show a favorable trade-off in balanced macro classification performance rather than universal superiority across all metrics**.
3. **Gate Behavior & Calibration Need:** The learned sigmoid fusion gate averaged `0.534` across test images (nearly balanced CNN/ViT weighting, slightly favoring local CNN features). As seen in [hybrid_cnn_vit_sample_predictions.png](../results/figures/hybrid_cnn_vit_sample_predictions.png), misclassified samples still exhibit high softmax confidence (`93.7%–96.1%`), reinforcing the next phase: **Uncertainty Quantification (MC Dropout + Temperature Scaling + Selective Abstention) and Explainability (Grad-CAM++, Attention Rollout, SHAP)**.

---

## 5. Saved Artifacts & Verification

- **Checkpoints & Config:** [hybrid_cnn_vit_best.pt](../checkpoints/hybrid_cnn_vit_best.pt), [hybrid_cnn_vit_last.pt](../checkpoints/hybrid_cnn_vit_last.pt), [hybrid_cnn_vit_config.json](../checkpoints/hybrid_cnn_vit_config.json)
- **Logs:** [hybrid_cnn_vit_training.log](../logs/hybrid_cnn_vit_training.log)
- **Tables & Reports:**
  - [hybrid_cnn_vit_history.csv](../results/tables/hybrid_cnn_vit_history.csv), [hybrid_cnn_vit_test_metrics.json](../results/tables/hybrid_cnn_vit_test_metrics.json), [hybrid_cnn_vit_classification_report.txt](../results/tables/hybrid_cnn_vit_classification_report.txt)
  - [model_comparison.csv](../results/tables/model_comparison.csv), [per_class_f1_auc_comparison.csv](../results/tables/per_class_f1_auc_comparison.csv)
- **Predictions:** [hybrid_cnn_vit_test_predictions.csv](../results/predictions/hybrid_cnn_vit_test_predictions.csv)
- **Figures:**
  - Individual: [hybrid_cnn_vit_training_curves.png](../results/figures/hybrid_cnn_vit_training_curves.png), [hybrid_cnn_vit_confusion_matrix.png](../results/figures/hybrid_cnn_vit_confusion_matrix.png), [hybrid_cnn_vit_roc_curves.png](../results/figures/hybrid_cnn_vit_roc_curves.png), [hybrid_cnn_vit_sample_predictions.png](../results/figures/hybrid_cnn_vit_sample_predictions.png)
  - 3-Way Comparison: [model_comparison_metrics.png](../results/figures/model_comparison_metrics.png), [model_comparison_roc.png](../results/figures/model_comparison_roc.png), [model_comparison_confusion_matrices.png](../results/figures/model_comparison_confusion_matrices.png), [model_comparison_training_curves.png](../results/figures/model_comparison_training_curves.png)
- **Tests & Inference Verification:** `python -m pytest tests -v` (**23 passed in 35.59s**, including [test_hybrid_model.py](../tests/test_hybrid_model.py)), plus standalone checkpoint loading & single-sample inference verified (`epoch=19`, `gate=0.5321`, `cnn_attn=(1, 49, 196)`, `vit_attn=(1, 1, 49)`).

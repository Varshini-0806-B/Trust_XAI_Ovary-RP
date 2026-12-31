# Proposed Model Report: Segmentation-Guided Hybrid CNN-ViT

**Project:** Trust XAI Ovary 2.0 — *An Uncertainty-Aware Hybrid CNN-ViT Framework for Explainable Ovarian Tumor Diagnosis*  
**Dataset Cohort:** MMOTU `OTU_2d` Leakage-Safe Splits (`Train: 1,027` / `Val: 221` / `Test: 221`, `8` classes)  
**Modules:** [tumor_focus.py](../preprocessing/tumor_focus.py), [seg_guided_dataset.py](../preprocessing/seg_guided_dataset.py), [seg_guided_hybrid.py](../models/seg_guided_hybrid.py), [train_seg_guided.py](../training/train_seg_guided.py), [evaluate_seg_guided.py](../evaluation/evaluate_seg_guided.py)

---

## 1. Segmentation-Guided Pipeline & Leakage Prevention

- **Strict Predicted-Mask Policy:** Every image in `train`, `val`, and `test` receives a soft probability mask $M_{\text{prob}} \in [0, 1]^{224 \times 224}$ generated solely by the trained **Attention U-Net** ([attention_unet_best.pt](../checkpoints/attention_unet_best.pt), Epoch 48) via [generate_predicted_masks.py](../preprocessing/generate_predicted_masks.py). **Ground-truth segmentation masks are never used as classification inputs.**
- **Predicted Mask Quality Audit ([predicted_mask_audit.json](../results/tables/predicted_mask_audit.json)):**
  - `train` (`n=1,027`): Dice vs. GT `0.8846`, IoU `0.8105`, ROI crops `1,026`, full-frame fallbacks `1`
  - `val` (`n=221`): Dice vs. GT `0.8156`, IoU `0.7285`, ROI crops `220`, full-frame fallbacks `1`
  - `test` (`n=221`): Dice vs. GT `0.8078`, IoU `0.7138`, ROI crops `221`, full-frame fallbacks `0`
- **Context-Preserving Tumor-Focused View ($I_{\text{tumor}}$):**
  1. Dilates and Gaussian-blurs $M_{\text{prob}}$ (`dilate_kernel=9`) to retain lesion wall/rim morphology.
  2. Crops around the predicted lesion bounding box (`prob >= 0.50`) expanded by a **20% context margin**, resizing back to `224x224` (falling back to the full frame if foreground `< 0.5%` or `> 85%`).
  3. Attenuates background outside the lesion rim to `bg_alpha = 0.30` (preserving `30%` surrounding stromal/pelvic context while suppressing scanner bezels and text).

---

## 2. Exact Architecture (`SegGuidedHybridCNNViT`)

1. **Shared-Weight CNN Branch (`efficientnet_b0`, `timm`):** Extracts local spatial tokens `(B, 49, 1280)` from both $I_{\text{orig}}$ and $I_{\text{tumor}}$, projected (`Linear -> LayerNorm -> GELU`) to `embed_dim=256` with spatial positional embeddings and learned view-type embeddings (`orig_view_embed`, `tumor_view_embed`).
2. **Global ViT Branch (`vit_small_patch16_224`, `timm`):** Encodes $I_{\text{orig}}$ into `[CLS]` + `196` patch tokens `(B, 197, 384)` projected to `embed_dim=256` to preserve full anatomical context.
3. **Tri-Stream Cross-Attention & Gated Fusion (`SegGuidedTriStreamFusion`):**
   - *Spatial View Gate (`cnn_view_gate`):* Per-token sigmoid gate blending $I_{\text{orig}}$ and $I_{\text{tumor}}$ CNN tokens into context-preserving spatial tokens.
   - *Bidirectional Cross-Attention (`4` heads):* Fused CNN tokens query ViT patches (`cnn_to_vit_attn`), while ViT `[CLS]` queries both tumor CNN tokens (`vit_to_tumor_attn`) and context-gated CNN tokens (`vit_to_ctx_attn`).
   - *Adaptive Tri-Stream Softmax Gate (`stream_gate`):* Computes per-sample weights $[w_{\text{orig}}, w_{\text{tumor}}, w_{\text{vit}}]$ over `[CNN-orig, CNN-tumor, ViT-orig]` plus residual interaction MLP.
4. **MC-Dropout Classification Head:** `Dropout(0.30) -> Linear(256, 128) -> GELU -> Dropout(0.30) -> Linear(128, 8)` (`27,530,887` total trainable parameters).

---

## 3. Training Summary

- **Optimizer & Schedule:** `AdamW` (`base_lr=4e-4`, `backbone_lr_multiplier=0.15`, `weight_decay=1e-3`), `2`-epoch linear warmup + `CosineAnnealingLR` (`min_lr=1e-6`), class-weighted Cross-Entropy (`label_smoothing=0.05`), `batch_size=16`, `seed=42`.
- **Smoke Test:** Passed 2-batch check (`head_delta=0.005055`, `gate_delta=0.068428`).
- **Training Convergence:** Completed `15` epochs; **Best Epoch `15`** selected strictly by validation Macro-F1 (`val_f1_macro=0.5654`, `val_acc=0.6471`, `val_roc_auc_macro=0.8659`).

---

## 4. Four-Way Held-Out Test Comparison (`n = 221`)

| Model | Best Ep | Val Acc | Val Macro-F1 | **Test Acc** | **Test Macro-P** | **Test Macro-R** | **Test Macro-F1** | **Test Weighted-F1** | **Test Macro-AUC** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **EfficientNet-B0** | 10 | **0.6968** | **0.6553** | 0.6968 | 0.5963 | 0.6042 | 0.5980 | **0.7022** | 0.8835 |
| **ViT-S/16** | 14 | 0.6923 | 0.6215 | 0.6561 | 0.6071 | 0.5954 | 0.5881 | 0.6542 | **0.9045** |
| **Hybrid CNN-ViT** | 19 | **0.6968** | 0.5978 | **0.7014** | 0.6222 | **0.6139** | **0.6142** | 0.6974 | 0.8737 |
| **Seg-Guided Hybrid (Proposed)** | 15 | 0.6471 | 0.5654 | 0.6516 | **0.6422** | 0.5711 | 0.5833 | 0.6441 | 0.8699 |

### Per-Class Test F1 & OvR ROC-AUC ([four_way_per_class_comparison.csv](../results/tables/four_way_per_class_comparison.csv))

| Class | Support | EffNet F1 | ViT F1 | Hybrid F1 | **Seg-Guided F1** | EffNet AUC | ViT AUC | Hybrid AUC | **Seg-Guided AUC** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0: Chocolate_Cyst` | 50 | **0.8125** | 0.7556 | 0.7879 | 0.7257 | 0.9506 | 0.9324 | **0.9523** | 0.9240 |
| `1: Serous_Cystadenoma` | 33 | 0.6032 | 0.5373 | 0.5938 | **0.6552** | 0.8880 | 0.8888 | **0.8956** | 0.8951 |
| `2: Teratoma` | 51 | **0.8713** | 0.7544 | 0.8381 | 0.6512 | **0.9707** | 0.9358 | 0.9653 | 0.9247 |
| `3: Theca_Cell_Tumor` | 13 | 0.6154 | **0.8333** | 0.6667 | 0.5455 | 0.8824 | **0.9741** | 0.9101 | 0.8961 |
| `4: Simple_Cyst` | 10 | 0.3333 | **0.4800** | 0.4762 | 0.4762 | 0.8550 | **0.9190** | 0.7374 | 0.8194 |
| `5: Normal_Ovary` | 40 | 0.6988 | 0.6216 | **0.7143** | 0.6869 | 0.8948 | 0.8996 | 0.8943 | **0.9080** |
| `6: Mucinous_Cystadenoma` | 16 | 0.5161 | 0.5405 | 0.4615 | **0.5625** | 0.8604 | 0.8369 | 0.8287 | **0.9338** |
| `7: High_Grade_Serous_Cystadenoma` | 8 | 0.3333 | 0.1818 | **0.3750** | 0.3636 | 0.7658 | **0.8498** | 0.8058 | 0.6579 |

---

## 5. Honest Scientific Analysis: Effect of Segmentation Guidance & Limitations

1. **Overall Performance vs. Baselines:** Under the current 15-epoch CPU training configuration, **Seg-Guided Hybrid CNN-ViT does not outperform the unguided Hybrid CNN-ViT on overall Accuracy (`0.6516` vs. `0.7014`) or Macro-F1 (`0.5833` vs. `0.6142`)**. It does achieve the **highest Macro Precision (`0.6422`)** across all 4 models and achieves the best per-class F1 on `Serous_Cystadenoma` (`0.6552`) and `Mucinous_Cystadenoma` (`0.5625`, `AUC=0.9338`), plus highest AUC on `Normal_Ovary` (`0.9080`).
2. **Gate Collapse Toward `CNN-Tumor` (`0.01 / 0.99 / 0.01`):** Logging of `stream_weights` shows the softmax gate collapsed early (by Epoch 2–3) to `w_cnn_tumor = 0.985`, down-weighting `CNN-orig` (`0.005`) and `ViT-orig` (`0.010`) in the gated sum. Consequently, when the Attention U-Net mask crops imperfectly or attenuates surrounding acoustic context (such as posterior acoustic shadowing in `Teratoma`, whose F1 dropped from `0.8381` to `0.6512`), the classifier relies too heavily on the cropped tumor stream.
3. **Quantified Impact of Segmentation Quality on Classification:** Post-hoc audit ([seg_guided_hybrid_test_metrics.json](../results/tables/seg_guided_hybrid_test_metrics.json)) confirms a direct dependency on predicted mask quality:
   - Mean segmentation Dice on **correctly** classified test cases: **`0.8238`**
   - Mean segmentation Dice on **misclassified** test cases: **`0.7778`**
   - Classification accuracy when predicted mask Dice $\ge 0.70$ (`n=179`): **`66.48%`**
   - Classification accuracy when predicted mask Dice $< 0.70$ (`n=42`): **`59.52%`** (a **-6.96 percentage point** drop; visually evident in `650.JPG` Dice `0.00`, `327.JPG` Dice `0.03`, and `465.JPG` Dice `0.07` in [seg_guided_hybrid_sample_predictions.png](../results/figures/seg_guided_hybrid_sample_predictions.png)).
4. **Actionable Research Insight for Next Iterations:** Removing the softmax winner-take-all gate bottleneck (or adding minimum stream-weight regularization / entropy penalty on `stream_gate`) and training longer with full-context preservation would prevent `CNN-tumor` gate collapse when segmentation masks are noisy.

---

## 6. Saved Artifacts & Verification

- **Checkpoints & Config:** [seg_guided_hybrid_best.pt](../checkpoints/seg_guided_hybrid_best.pt), [seg_guided_hybrid_last.pt](../checkpoints/seg_guided_hybrid_last.pt), [seg_guided_hybrid_config.json](../checkpoints/seg_guided_hybrid_config.json)
- **Logs & Tables:** [seg_guided_hybrid_training.log](../logs/seg_guided_hybrid_training.log), [seg_guided_hybrid_history.csv](../results/tables/seg_guided_hybrid_history.csv), [seg_guided_hybrid_test_metrics.json](../results/tables/seg_guided_hybrid_test_metrics.json), [seg_guided_hybrid_classification_report.txt](../results/tables/seg_guided_hybrid_classification_report.txt), [four_way_model_comparison.csv](../results/tables/four_way_model_comparison.csv), [four_way_per_class_comparison.csv](../results/tables/four_way_per_class_comparison.csv)
- **Predictions:** [seg_guided_hybrid_test_predictions.csv](../results/predictions/seg_guided_hybrid_test_predictions.csv)
- **Plots:**
  - Individual: [seg_guided_tumor_representations.png](../results/figures/seg_guided_tumor_representations.png), [seg_guided_hybrid_training_curves.png](../results/figures/seg_guided_hybrid_training_curves.png), [seg_guided_hybrid_confusion_matrix.png](../results/figures/seg_guided_hybrid_confusion_matrix.png), [seg_guided_hybrid_roc_curves.png](../results/figures/seg_guided_hybrid_roc_curves.png), [seg_guided_hybrid_sample_predictions.png](../results/figures/seg_guided_hybrid_sample_predictions.png)
  - 4-Way Comparison: [four_way_comparison_metrics.png](../results/figures/four_way_comparison_metrics.png), [four_way_comparison_roc.png](../results/figures/four_way_comparison_roc.png), [four_way_confusion_matrices.png](../results/figures/four_way_confusion_matrices.png), [four_way_training_curves.png](../results/figures/four_way_training_curves.png)
- **Verification:** `python -m pytest tests -v` (**27 passed in 64.49s**, including [test_seg_guided_model.py](../tests/test_seg_guided_model.py)) and end-to-end `AttentionUNet -> SegGuidedHybridCNNViT` inference verified.

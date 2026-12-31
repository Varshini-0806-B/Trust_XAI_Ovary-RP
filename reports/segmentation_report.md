# Attention U-Net Ovarian Tumor Segmentation Report

**Project:** Trust XAI Ovary 2.0 — *An Uncertainty-Aware Hybrid CNN-ViT Framework for Explainable Ovarian Tumor Diagnosis*  
**Dataset Cohort:** MMOTU `OTU_2d` Leakage-Safe Splits (`Train: 1,027` / `Val: 221` / `Test: 221`)  
**Model:** 5-Stage Attention U-Net ([attention_unet.py](../models/attention_unet.py))

---

## 1. Model Architecture & Hardware Adaptation

- **Architecture:** 5-stage Encoder–Decoder U-Net (`features = [16, 32, 64, 128, 256]`) with 4 skip connections, 4 additive soft **Attention Gates** (`AttentionGate`), bilinear upsampling blocks (`UpAttentionBlock`), spatial dropout (`0.10`), and a `1x1` segmentation head (`2,182,781` trainable parameters).
- **Hardware & CPU Configuration:** Executed on `CPU` (`12th Gen Intel Core i7-1255U`, `torch==2.15.0+cpu`, `8` intra-op threads, `torch.channels_last` memory format, `batch_size=16`, `224x224` input resolution). No CUDA GPU was available; channel widths (`base=16`) were adapted from standard `64`-base U-Net (`~34M` params) to `2.18M` params so 50 epochs train reproducibly on CPU (`~3.7–4.5 min/epoch` active compute time).

---

## 2. Training Protocol & Verification

- **Loss Function:** Combined Soft Dice + Binary Cross-Entropy with Logits (`0.5 * BCE + 0.5 * Dice`, [losses.py](../training/losses.py)).
- **Optimizer & Scheduler:** `AdamW(lr=1e-3, weight_decay=1e-4)` with gradient clipping (`1.0`) and `ReduceLROnPlateau(mode="max", factor=0.5, patience=3, min_lr=1e-6)` monitoring validation Dice.
- **Model Selection Policy:** Best checkpoint ([attention_unet_best.pt](../checkpoints/attention_unet_best.pt)) selected strictly by **validation Dice**; held-out test images (`otu2d_test.csv`) were never touched during training or hyperparameter selection.
- **Smoke Test Verification:** Ran `python -m training.train_segmentation --smoke-test` (`2` train batches + `2` val batches), verifying forward pass, combined Dice+BCE loss, backpropagation, AdamW weight update (`weight_delta=0.007617`), and checkpoint save/load roundtrip before full training.
- **Training Progression (`50` Epochs Completed):**
  - Epoch 01: `train_loss=0.5314`, `val_loss=0.4844`, `val_dice=0.5655`, `val_iou=0.4384`
  - Epoch 10: `train_loss=0.2444`, `val_loss=0.2290`, `val_dice=0.7436`, `val_iou=0.6439`
  - Epoch 25 (`lr=5.0e-4`): `train_loss=0.1810`, `val_loss=0.1895`, `val_dice=0.7847`, `val_iou=0.6922`
  - Epoch 36 (`lr=2.5e-4`): `train_loss=0.1385`, `val_loss=0.1702`, `val_dice=0.8091`, `val_iou=0.7213`
  - **Epoch 48 (`lr=1.25e-4`, Best Checkpoint):** `train_loss=0.1183`, **`val_loss=0.1667`**, **`val_dice=0.8156`**, **`val_iou=0.7285`**, `val_precision=0.8207`, `val_recall=0.8583`, `val_specificity=0.9773`
  - Epoch 50: `train_loss=0.1158`, `val_loss=0.1753`, `val_dice=0.8004`, `val_iou=0.7132`

---

## 3. Held-Out Test Set Evaluation (`n = 221`)

Evaluated strictly once using `checkpoints/attention_unet_best.pt` (Epoch 48, threshold `0.5`) via [evaluate_segmentation.py](../evaluation/evaluate_segmentation.py):

### Overall Test Metrics ([segmentation_test_metrics.json](../results/tables/segmentation_test_metrics.json))

| Metric | Per-Image Mean (± Std) | Global (Micro) Score |
| --- | ---: | ---: |
| **Dice Coefficient** | **0.8078** (± 0.1949) | **0.8688** |
| **IoU (Jaccard Index)** | **0.7138** (± 0.2251) | **0.7681** |
| **Precision** | **0.8189** | **0.8716** |
| **Recall (Sensitivity)** | **0.8596** | **0.8660** |
| **Specificity** | **0.9790** | **0.9789** |

### Per-Class Test Breakdown ([segmentation_test_per_class.csv](../results/tables/segmentation_test_per_class.csv))

| Class | Test Samples | Mean Dice (± Std) | Mean IoU (± Std) | Mean Precision | Mean Recall | Mean Specificity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Mucinous_Cystadenoma` | 16 | **0.9409** (± 0.0611) | **0.8935** (± 0.0955) | 0.9454 | 0.9435 | 0.9879 |
| `Serous_Cystadenoma` | 33 | **0.9126** (± 0.1095) | **0.8536** (± 0.1480) | 0.9413 | 0.8951 | 0.9913 |
| `High_Grade_Serous_Cystadenoma` | 8 | **0.8217** (± 0.1008) | **0.7073** (± 0.1332) | 0.9334 | 0.7442 | 0.9952 |
| `Chocolate_Cyst` | 50 | **0.8035** (± 0.2111) | **0.7121** (± 0.2380) | 0.7883 | 0.8936 | 0.9745 |
| `Simple_Cyst` | 10 | **0.7941** (± 0.2286) | **0.7048** (± 0.2729) | 0.7220 | 0.9799 | 0.9585 |
| `Teratoma` | 51 | **0.7901** (± 0.1804) | **0.6823** (± 0.2039) | 0.8196 | 0.8111 | 0.9732 |
| `Theca_Cell_Tumor` | 13 | **0.7857** (± 0.1426) | **0.6676** (± 0.1910) | 0.8215 | 0.8155 | 0.9719 |
| `Normal_Ovary` | 40 | **0.7039** (± 0.2406) | **0.5872** (± 0.2476) | 0.7049 | 0.8231 | 0.9826 |

---

## 4. Qualitative Observations & Error Analysis

- **Strong Cystic & Large-Mass Localization:** Well-circumscribed cystic lesions (`Mucinous_Cystadenoma` Dice `0.9409`, `Serous_Cystadenoma` Dice `0.9126`, e.g., `338.JPG` Dice `0.984`) and large chocolate cysts (`13.JPG` Dice `0.982`) achieve close boundary alignment.
- **Challenging Cases:**
  1. `Normal_Ovary` exhibits the lowest mean Dice (`0.7039`) and highest variance (`± 0.2406`) because normal ovarian parenchyma has subtle acoustic boundaries compared to fluid-filled cysts (e.g., `650.JPG`).
  2. Multi-lesion / multi-hypoechoic region ambiguity (e.g., `327.JPG`, `Chocolate_Cyst`, Dice `0.033`) occurs when a scan contains a secondary hypoechoic region outside the single annotated target mask.
- **Validation-to-Test Generalization:** Mean Dice drops less than 0.01 from validation (`0.8156`) to held-out test (`0.8078`), confirming the leakage-safe dHash group split generalized reliably without overfitting.

---

## 5. Saved Artifacts & Verification Tests

- **Checkpoints & Config:** [attention_unet_best.pt](../checkpoints/attention_unet_best.pt), [attention_unet_last.pt](../checkpoints/attention_unet_last.pt), [attention_unet_config.json](../checkpoints/attention_unet_config.json)
- **Logs:** [segmentation_training.log](../logs/segmentation_training.log)
- **Metrics & History:** [segmentation_history.csv](../results/tables/segmentation_history.csv), [segmentation_test_metrics.json](../results/tables/segmentation_test_metrics.json), [segmentation_test_per_class.csv](../results/tables/segmentation_test_per_class.csv)
- **Predictions:** [segmentation_test_predictions.csv](../results/predictions/segmentation_test_predictions.csv) and `221` binary mask PNGs in `results/predictions/segmentation_masks/`
- **Figures:** [segmentation_training_curves.png](../results/figures/segmentation_training_curves.png), [segmentation_test_predictions.png](../results/figures/segmentation_test_predictions.png)
- **Tests:** [test_segmentation.py](../tests/test_segmentation.py) (plus environment, inspection, and preprocessing suites)

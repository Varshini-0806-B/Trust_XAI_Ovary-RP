# Trust XAI Ovary 2.0 — Research Project Plan & Architecture Specification

**Project Title:** Trust XAI Ovary 2.0: An Uncertainty-Aware Hybrid CNN-ViT Framework for Explainable Ovarian Tumor Diagnosis

---

## 1. Research Objective

Build a reproducible, end-to-end, research-grade deep learning framework for ovarian tumor diagnosis that combines:
1. **Hybrid CNN + Vision Transformer (ViT) representation learning** (local fine-grained texture + global morphological context).
2. **Calibrated Uncertainty Quantification** (Monte Carlo Dropout, Deep Ensembles / Snapshot Ensembles, Temperature Scaling, Expected Calibration Error, and selective prediction/abstention on ambiguous cases).
3. **Multi-Faceted Explainable AI (XAI)** (Grad-CAM++ for CNN spatial saliency, ViT Attention Rollout for global token attribution, and SHAP for quantitative feature/region attribution).
4. **Clinical Decision-Support Integration** via an interactive Streamlit application displaying calibrated probabilities, uncertainty warnings, and side-by-side XAI explanations.

---

## 2. Compute Profile & CPU Training Strategy

Based on the verified workstation inspection:
- **CPU:** 12th Gen Intel(R) Core(TM) i7-1255U (10 cores, 12 logical processors)
- **RAM:** ~15.68 GiB (16 GB)
- **GPU:** Intel(R) Iris(R) Xe Graphics (integrated; no NVIDIA GPU / no CUDA)
- **Execution Mode:** CPU (`torch` CPU build)

Because CUDA is unavailable, the pipeline is engineered to remain genuinely trainable and reproducible on CPU:
- **CPU-viable backbones:** Default configuration uses pretrained `resnet34` (CNN) + `vit_tiny_patch16_224` (ViT) from `timm`, projected to a 256-D fusion space.
- **Two-stage transfer learning:**
  - *Stage 1 (Feature-Adapter Warmup):* Freeze early pretrained backbone blocks and train the fusion module, projection heads, and classifier first (fast convergence on CPU).
  - *Stage 2 (Selective Unfreezing):* Unfreeze upper CNN stage and top ViT transformer blocks with a reduced backbone learning-rate multiplier (`0.2x`) and cosine decay.
- **CPU memory & throughput settings:** `batch_size=16`, `image_size=224`, `num_workers=0` (safe Windows multiprocessing default, benchmarked later), capped intra-op threads (`torch.set_num_threads`) to prevent CPU thrashing.
- **Optional external GPU scaling:** All device calls route through `utils/device.py`, so moving checkpoints or configs to a CUDA machine later requires zero code changes (`device.preferred: "auto"`).

---

## 3. Architectural Design

```text
                       Input Image (3 x 224 x 224)
                      /                           \
                     v                             v
      +-----------------------------+   +-----------------------------+
      |   Local Branch (CNN)        |   |   Global Branch (ViT)       |
      |   timm: resnet34            |   |   timm: vit_tiny_patch16_224|
      |   Output: spatial feature   |   |   Output: CLS + patch tokens|
      |   map (B, C_cnn, H', W')    |   |   (B, N_patches + 1, D_vit) |
      +--------------+--------------+   +--------------+--------------+
                     |                                 |
      Project to D=256 + Spatial Flatten     Project to D=256
      (B, H'*W', 256)                        (B, N+1, 256)
                     \                                 /
                      v                               v
               +---------------------------------------------+
               |     Cross-Attention & Gated Fusion          |
               |  - CNN queries ViT patch context            |
               |  - ViT CLS queries CNN spatial tokens       |
               |  - Sigmoid gating weights local vs global   |
               +----------------------+----------------------+
                                      |
                                      v
               +---------------------------------------------+
               |   Uncertainty-Aware Classification Head     |
               |  - LayerNorm -> Linear -> GELU -> Dropout   |
               |  - Linear -> Class Logits                   |
               |  - MC Dropout (T stochastic passes)         |
               |  - Post-hoc Temperature Scaling             |
               +----------------------+----------------------+
                                      |
          +---------------------------+---------------------------+
          v                           v                           v
 Calibrated Probabilities     Uncertainty Metrics         XAI Explanations
 & Abstention Flag            (Predictive Entropy,        - Grad-CAM++ (CNN)
 (High / Moderate / Low       Mutual Information,         - Attention Rollout (ViT)
  Confidence)                 ECE / Brier Score)          - SHAP Attribution
```

### Why Hybrid CNN-ViT for Ovarian Tumor Imaging?
- **CNN Branch (Inductive Bias for Local Texture):** Ovarian lesions (ultrasound or histopathology) rely heavily on local edge sharpness, cystic vs. solid echotexture, papillary projections, and micro-patterns. Convolutional layers capture translation-equivariant local motifs efficiently even on modest datasets.
- **ViT Branch (Global Spatial Relationships):** Self-attention models long-range relationships across the entire mass (overall morphology, symmetry, septation continuity, and surrounding tissue context).
- **Cross-Attention Gated Fusion:** Instead of naive concatenation, cross-attention aligns CNN spatial tokens with ViT patch tokens while a learned gate balances local vs. global contribution per sample.

---

## 4. Step-by-Step Implementation Plan

### Step 1: Environment & Core Infrastructure *(Current Milestone)*
- Isolated Python 3.12 virtual environment (`.venv`) with verified CPU PyTorch and scientific/XAI stack.
- Config management (`config/default.yaml`), logging (`utils/logging_utils.py`), device selection (`utils/device.py`), reproducibility (`utils/reproducibility.py`), and smoke tests (`tests/test_environment_and_utils.py`).

### Step 2: Dataset Ingestion & Preprocessing (`dataset/`, `preprocessing/`)
- Acquire and verify a real public ovarian tumor dataset (e.g., MMOTU / OTU_2d ovarian ultrasound dataset or curated ovarian histopathology/ultrasound benchmark, confirmed with the user before downloading).
- Audit class distribution, image dimensions, corrupted files, and duplicate hashes.
- Implement deterministic stratified train/val/test splits (`70% / 15% / 15%`) — grouped by patient/case ID if metadata is available to prevent data leakage.
- Build preprocessing & Albumentations augmentation pipeline (aspect-preserving resize/pad, optional CLAHE contrast enhancement for ultrasound, flips/rotations/mild brightness-contrast jitter for train only).

### Step 3: Models & Ablation Baselines (`models/`)
- Implement modular baselines in `timm` for rigorous comparison:
  1. Pure CNN baseline (`resnet34`)
  2. Pure ViT baseline (`vit_tiny_patch16_224`)
  3. Simple Concatenation Hybrid CNN-ViT
  4. **Proposed:** Cross-Attention Gated Hybrid CNN-ViT with MC Dropout head
- Verify parameter counts, FLOPs/latency on CPU, and gradient flow with unit tests.

### Step 4: Training Pipeline (`training/`)
- Implement `Trainer` with AdamW, cosine LR schedule with warmup, class-weighted / label-smoothed cross-entropy, gradient clipping, early stopping, CSV/JSON epoch history logging, and best-checkpoint persistence.
- Run sanity check (overfit small batch) before full training.

### Step 5: Uncertainty Quantification & Calibration (`uncertainty/`)
- Implement MC Dropout inference ($T=20$ stochastic forward passes) returning mean probabilities, predictive entropy (total uncertainty), and mutual information (epistemic uncertainty).
- Implement post-hoc **Temperature Scaling** fitted on the validation set to minimize NLL and ECE.
- Implement **Selective Prediction / Abstention** curve (accuracy-vs-coverage) and clinical triage thresholds ("Automated Suggestion" vs. "Uncertain — Refer for Expert Review").

### Step 6: Explainability Suite (`explainability/`)
- **Grad-CAM++:** Target the final spatial convolutional block of the CNN branch to localize lesion subregions driving the prediction.
- **ViT Attention Rollout:** Aggregate multi-head self-attention matrices across transformer layers with residual connections to visualize global spatial focus.
- **SHAP:** Quantify regional superpixel / fused-representation contributions and compare XAI faithfulness (deletion/insertion curves).

### Step 7: Evaluation & Ablation Study (`evaluation/`, `results/`, `reports/`)
- Evaluate on held-out test split: Accuracy, Macro-F1, Precision, Recall, Specificity, AUROC, AUPRC, Confusion Matrix, Brier Score, ECE, Reliability Diagrams, and Uncertainty-Error correlation.
- Run paired statistical significance tests (e.g., McNemar's test / bootstrap CIs) comparing Pure CNN vs. Pure ViT vs. Hybrid Cross-Attention model.

### Step 8: Streamlit Clinical Decision-Support App (`application/`)
- Build an interactive Streamlit interface allowing users to upload an ovarian tumor image, inspect the calibrated prediction, view uncertainty & abstention status, and compare Grad-CAM++, Attention Rollout, and SHAP overlays side-by-side.

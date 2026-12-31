# Trust XAI Ovary 2.0 — Step-by-Step Project Walkthrough Report

**Project Title:** Trust XAI Ovary 2.0: An Uncertainty-Aware Hybrid CNN-ViT Framework for Explainable Ovarian Tumor Diagnosis  
**Workspace:** `E:\Research Project 2\Trust_XAI_Ovary_2`

---

## Step 1: Environment & Hardware Inspection
- **Verified Hardware:** Windows 11 Home (64-bit), 12th Gen Intel Core i7-1255U (10 cores / 12 logical processors), 16 GB RAM, Intel Iris Xe Graphics (no NVIDIA GPU / no CUDA).
- **Environment Setup:** Created an isolated Python `3.12.10` virtual environment (`.venv`) configured for CPU execution (`torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`, `cpu_threads=8`), alongside `timm`, `albumentations`, `opencv-python`, `scikit-learn`, `shap`, `grad-cam`, `streamlit`, `matplotlib`, `pandas`, and `pytest` ([`requirements.txt`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/requirements.txt)).
- **Project Utilities:** Built configuration loading ([`config/default.yaml`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/config/default.yaml)), deterministic seeding (`seed=42`), logging, JSON I/O, and CPU thread configuration in `utils/`.

---

## Step 2: Dataset Collection, Inspection & Splitting
- **Data Source:** **MMOTU (Multi-Modality Ovarian Tumor Ultrasound)** dataset, stored in `dataset/raw/MMOTU/` (`1,639` images across subsets).
- **Primary Subset (`OTU_2d`):** `1,469` RGB ultrasound images (`.JPG`) paired with `1,469` binary lesion segmentation masks (`_binary.PNG`) across **8 ovarian tumor categories**:
  `Chocolate_Cyst`, `Serous_Cystadenoma`, `Teratoma`, `Theca_Cell_Tumor`, `Simple_Cyst`, `Normal_Ovary`, `Mucinous_Cystadenoma`, `High_Grade_Serous_Cystadenoma` ([`results/tables/mmotu_inspection_report.json`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/results/tables/mmotu_inspection_report.json)).
- **Preprocessing & Augmentation (`preprocessing/`):**
  - Resized images to `224×224` with ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
  - Training-only Albumentations geometric + intensity augmentations (masks synchronized with `INTER_NEAREST`, zero augmentation on validation/test).
- **Leakage-Free Splitting (`dataset/splits/`):**
  - Stratified **70% Train (`1,027`) / 15% Validation (`221`) / 15% Test (`221`)**, grouped by perceptual dHash (`group_id`) so near-duplicate images never cross split boundaries (`0` sample overlap, `0` group overlap).

---

## Step 3: Models Used & How They Were Trained

All models were trained on CPU using the training split (`1,027` images), monitored on validation (`221` images) with AdamW, learning-rate scheduling, early stopping, and best-checkpoint saving (`checkpoints/`):

1. **Attention U-Net (Segmentation) — `models/attention_unet.py`**
   - Encoder-decoder with attention-gated skip connections trained using combined **Dice + Binary Cross-Entropy (BCE)** loss.
   - **Saved Checkpoint:** [`checkpoints/attention_unet_best.pt`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/checkpoints/attention_unet_best.pt) (Best Epoch **48**, Val Dice `0.8156`).
   - **Test Set (`n=221`):** Mean Dice **`0.8078 ± 0.1949`**, Mean IoU **`0.7138 ± 0.2251`**, Precision `0.8189`, Recall `0.8596`, Specificity `0.9790`.

2. **EfficientNet-B0 (CNN Baseline) — `models/classifiers.py`**
   - Pretrained `efficientnet_b0` with an 8-class classification head trained with Cross-Entropy loss.
   - **Saved Checkpoint:** [`checkpoints/efficientnet_b0_best.pt`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/checkpoints/efficientnet_b0_best.pt) (Best Epoch **10**).
   - **Test Set:** Accuracy `0.6968`, Macro-F1 `0.5980`, Macro-AUC `0.8835`, ECE `0.1017`, Brier **`0.4641`**.

3. **ViT-S/16 (Transformer Baseline) — `models/classifiers.py`**
   - Pretrained `vit_small_patch16_224` (chosen as CPU-tractable ViT) with an 8-class head.
   - **Saved Checkpoint:** [`checkpoints/vit_small_best.pt`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/checkpoints/vit_small_best.pt) (Best Epoch **14**).
   - **Test Set:** Accuracy `0.6561`, Macro-F1 `0.5881`, Macro-AUC **`0.9045`**, ECE **`0.0814`**, Brier `0.4946`.

4. **Hybrid CNN-ViT — `models/hybrid_cnn_vit.py`**
   - Dual-branch `efficientnet_b0` + `vit_small_patch16_224` with cross-attention gated feature fusion and differential learning rates.
   - **Saved Checkpoint:** [`checkpoints/hybrid_cnn_vit_best.pt`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/checkpoints/hybrid_cnn_vit_best.pt) (Best Epoch **19**).
   - **Test Set:** Accuracy **`0.7014`**, Macro-F1 **`0.6142`**, Macro-AUC `0.8737`, ECE `0.1045`, Brier `0.4672`.

5. **Proposed Segmentation-Guided Hybrid CNN-ViT — `models/seg_guided_hybrid.py`**
   - Uses **predicted** Attention U-Net masks (never ground-truth test masks) via [`preprocessing/tumor_focus.py`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/preprocessing/tumor_focus.py) to build a tumor-focused view (`I_tumor`) alongside the original ultrasound (`I_orig`).
   - Shared-weight `efficientnet_b0` encodes both `I_orig` and `I_tumor`, `vit_small_patch16_224` encodes `I_orig`, and `SegGuidedTriStreamFusion` combines all three streams with bidirectional cross-attention + learned gating + MC-Dropout classifier head (`p=0.3`).
   - **Saved Checkpoint:** [`checkpoints/seg_guided_hybrid_best.pt`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/checkpoints/seg_guided_hybrid_best.pt) (Best Epoch **15**).
   - **Test Set:** Accuracy `0.6516`, Macro-Precision **`0.6422`**, Macro-F1 `0.5833`, Macro-AUC `0.8699`.

---

## Step 4: Uncertainty Estimation & Confidence Calibration (`uncertainty/`)
- **Monte Carlo Dropout (`uncertainty/mc_dropout.py`):** Runs `T = 20` stochastic forward passes with `Dropout` (`p=0.3`) active in fusion/classifier layers while keeping normalization layers in `.eval()` mode.
- **Temperature Scaling (`uncertainty/calibration.py`):** Fitted strictly on validation MC logits (`T = 1.136544`, never using test data).
- **Trust Gate:** Selected predictive-entropy threshold strictly on validation (`H > 1.294051` via Youden's $J$ with `min_coverage >= 0.50`). On the untouched test set, accepted predictions (`57.47%` coverage, `127/221`) achieved **75.59% selective accuracy** (`+9.98` pp over full test set), while flagging `94/221` uncertain cases (`47.87%` error rate) with `"Prediction uncertainty is elevated. Expert review is recommended."`

---

## Step 5: Explainable AI (XAI) (`explainability/`)
- **Grad-CAM++ (`explainability/grad_cam_pp.py`):** Extracts spatial saliency from `cnn_backbone.conv_head` for both original and tumor-focused CNN streams.
- **ViT Attention (`explainability/vit_attention.py`):** Computes 12-layer ViT self-attention rollout + `ViT->Tumor` cross-attention + tri-stream gate weights.
- **SHAP (`explainability/shap_explainer.py`):** Uses `shap.PartitionExplainer` with a `blur(16,16)` masker and bounded `max_evals` budget for CPU tractability.

---

## Step 6: Building the Streamlit Application Dashboard (`application/`)
1. **[`application/data_loader.py`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/application/data_loader.py):** Reads real saved checkpoints, `mmotu_inspection_report.json`, comparison/ablation CSVs, segmentation/uncertainty JSONs, and generated figures (no hardcoded metrics).
2. **[`application/predictor.py`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/application/predictor.py):** Validates uploaded PNG/JPG/JPEG images in memory (never writes patient images to disk), runs `AttentionUNet` -> tumor-focus -> `SegGuidedHybridCNNViT` MC Dropout + temperature scaling -> trust gate -> Grad-CAM++ / ViT Attention / optional SHAP.
3. **[`application/report_generator.py`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/application/report_generator.py):** Exports a standalone A4 **PDF** research report (`build_pdf_analysis_report`) using `matplotlib.backends.backend_pdf.PdfPages` with safety disclaimer, probability chart, uncertainty metrics, and visual overlays.
4. **[`application/app.py`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/application/app.py):**
   - **Clinician Sign-In:** Session-only sign-in form (`OVARY-XAI` access code) with a clean white clinician badge in the sidebar.
   - **Clean White Dashboard & Colorful KPIs:** Pure white workspace with 4 gradient KPI cards (teal, indigo, amber, rose), multi-color charts, and crisp white sidebar navigation bars (`Dashboard`, `Ultrasound Analysis`, `Model Comparison`, `Explainability`, `About the Project`).
5. **[`run.bat`](file:///E:/Research%20Project%202/Trust_XAI_Ovary_2/run.bat):** One-click Windows launcher for `streamlit run application/app.py`.

---

## Step 7: End-to-End Verification
- **Full Test Suite:** `.\.venv\Scripts\python.exe -m pytest tests -v` — **40 passed** (covering dataset, preprocessing, segmentation, baselines, hybrid, seg-guided hybrid, uncertainty/calibration, XAI, PDF report generation, and Streamlit `AppTest`).
- **Live Server Probe:** `streamlit run application/app.py` verified returning `HTTP 200`.

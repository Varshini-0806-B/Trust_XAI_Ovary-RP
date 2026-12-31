# Preprocessing, Augmentation & Data Splitting Report

**Project:** Trust XAI Ovary 2.0 — *An Uncertainty-Aware Hybrid CNN-ViT Framework for Explainable Ovarian Tumor Diagnosis*  
**Dataset:** MMOTU (`OTU_2d` primary cohort: `1,469` images; `OTU_3d` external CEUS cohort: `170` images)  
**Configuration:** [default.yaml](../config/default.yaml)

---

## 1. Image Preprocessing Pipeline ([transforms.py](../preprocessing/transforms.py))

All preprocessing steps are configurable via `data.preprocessing` in [default.yaml](../config/default.yaml):

- **Consistent Format & Grayscale Handling:** `load_and_validate_image` reads images with Pillow and converts grayscale (`L`), `LA`, `RGBA`, and paletted (`P`) images into 3-channel `RGB` `uint8` arrays (`H x W x 3`).
- **Quality Checks:** Rejects missing files, malformed shapes (`< 8 px` or non-3-channel), and flat/corrupted frames (`std < min_std_threshold`, default `2.0`).
- **Optional Speckle-Noise Reduction:** `apply_speckle_reduction` supports edge-preserving `bilateral` filtering (`cv2.bilateralFilter`) and `median` filtering (`cv2.medianBlur`), disabled by default (`use_speckle_reduction: false`) and configurable for ablation experiments. Applied **only** to images, never to masks.
- **Contrast Enhancement (CLAHE):** `apply_clahe` converts RGB to LAB color space and applies Contrast Limited Adaptive Histogram Equalization (`clipLimit=2.0`, `tileGridSize=(8, 8)`) on the luminance (`L`) channel only (`use_clahe: true`), improving cyst wall and septation visibility without introducing color distortion.
- **Resizing (`224x224`):** Supports `"direct"` (`A.Resize`, `INTER_AREA` for image) and `"letterbox"` (`A.LongestMaxSize` + zero-padded `A.PadIfNeeded`) resizing. Masks strictly use `cv2.INTER_NEAREST`.
- **Normalization:** Standard ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) via `A.Normalize` + `ToTensorV2()` for pretrained CNN and ViT backbones, paired with `denormalize_tensor` for visualization.
- **Mask Handling:** `load_and_validate_mask` verifies exact `(H, W)` correspondence with the source image and converts masks to strict binary `{0, 1}` values (`uint8` during transforms, `torch.long` in tensors).

---

## 2. Medical Ultrasound Augmentation ([transforms.py](../preprocessing/transforms.py))

Training-only augmentation is implemented via **Albumentations (`2.0.8`)** and strictly disabled on validation and test pipelines:

| Transform | Configuration | Rationale for Ovarian Ultrasound | Applied to Mask? |
| --- | --- | --- | --- |
| `RandomResizedCrop` | `scale=(0.85, 1.0)`, `ratio=(0.9, 1.1)`, `p=0.35` | Mild framing robustness without cropping lesions out of view | Yes (`INTER_NEAREST`) |
| `HorizontalFlip` | `p=0.5` | Left/right adnexal symmetry is anatomically valid | Yes |
| `VerticalFlip` | **`p=0.0` (disabled)** | Ultrasound transducer fan origin (top) and posterior acoustic shadowing (bottom) are physically directional | — |
| `Affine` | `rotate=(-15°, +15°)`, `scale=(0.90, 1.10)`, `translate=(-5%, +5%)`, `p=0.7` | Simulates realistic probe tilt and depth variations (`fill=0`, `fill_mask=0`) | Yes (`INTER_NEAREST`) |
| `RandomBrightnessContrast` | `brightness_limit=0.12`, `contrast_limit=0.12`, `p=0.5` | Simulates gain/TGC console differences across scanners | **No (image only)** |

---

## 3. Leakage-Safe Stratified Group Splitting ([create_splits.py](../preprocessing/create_splits.py))

### Patient Identifier Limitation & Leakage Mitigation
- **Limitation:** The official MMOTU release contains anonymized sequential filenames (`1.JPG`–`1469.JPG`) and no patient or exam identifiers.
- **Near-Duplicate Grouping:** Prior inspection detected `195` near-duplicate pairs (`64-bit dHash` Hamming distance $\le 4$) in `OTU_2d`. We clustered all connected near-duplicate pairs into **`1,289` disjoint groups** (`124` multi-image groups, max size `16`) using Union-Find, then ran deterministic stratified group splitting (`seed=42`).
- **Cross-Modality Isolation:** The `170` CEUS scans (`OTU_3d`) are saved separately in [otu3d_external.csv](../dataset/splits/otu3d_external.csv) for external domain evaluation and never mixed into `OTU_2d` splits.

### Split Distribution (`OTU_2d`, $N = 1,469$)

| Split | Target Ratio | Actual Count | Actual % |
| --- | ---: | ---: | ---: |
| **Train** ([otu2d_train.csv](../dataset/splits/otu2d_train.csv)) | 70.0% | **1,027** | **69.91%** |
| **Validation** ([otu2d_val.csv](../dataset/splits/otu2d_val.csv)) | 15.0% | **221** | **15.04%** |
| **Test** ([otu2d_test.csv](../dataset/splits/otu2d_test.csv)) | 15.0% | **221** | **15.04%** |

**Per-Class Split Counts (All 8 Classes Preserved):**
- `0_Chocolate_Cyst` (`336`): `236` train / `50` val / `50` test
- `1_Serous_Cystadenoma` (`219`): `153` train / `33` val / `33` test
- `2_Teratoma` (`336`): `235` train / `50` val / `51` test
- `3_Theca_Cell_Tumor` (`88`): `61` train / `14` val / `13` test
- `4_Simple_Cyst` (`66`): `46` train / `10` val / `10` test
- `5_Normal_Ovary` (`267`): `187` train / `40` val / `40` test
- `6_Mucinous_Cystadenoma` (`104`): `72` train / `16` val / `16` test
- `7_High_Grade_Serous_Cystadenoma` (`53`): `37` train / `8` val / `8` test

**Leakage Audit ([split_metadata.json](../dataset/splits/split_metadata.json)):**
- Sample overlaps across splits: **`0`**
- Near-duplicate group overlaps across splits: **`0`**
- Cross-split near-duplicate pairs (`dHash <= 4`): **`0`**

---

## 4. PyTorch Dataset & DataLoader ([dataset.py](../preprocessing/dataset.py))

- `MMOTUDataset` supports `task="classification"`, `"segmentation"`, and `"multitask"` (image + binary mask + class label), with optional `return_metadata=True` for XAI traceability.
- `verify_alignment()` validates file existence, `sample_id` correspondence across images and `*_binary.PNG` masks, and valid label bounds `0..7` at initialization.
- `build_dataloaders` constructs deterministic `train`/`val`/`test` DataLoaders using `seed_worker` and `get_torch_generator(42)`, plus `compute_class_weights` and optional `WeightedRandomSampler` for class imbalance.

---

## 5. Visualizations & Automated Verification

- **Visualizations ([visualize_splits.py](../preprocessing/visualize_splits.py)):**
  - [mmotu_split_distributions.png](../results/figures/mmotu_split_distributions.png)
  - [mmotu_augmented_samples.png](../results/figures/mmotu_augmented_samples.png)
- **Test Suite ([test_preprocessing_pipeline.py](../tests/test_preprocessing_pipeline.py)):**
  - Ran `python -m pytest tests -v`: **13 passed in 6.67s** (covering environment, inspection utilities, grayscale/RGB quality checks, CLAHE/speckle ops, nearest-neighbor binary mask invariants, validation determinism, split ratios & zero leakage, all 3 Dataset task modes, and DataLoader batch shapes).

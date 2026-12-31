# MMOTU Dataset Inspection & Verification Report

**Project:** Trust XAI Ovary 2.0 — *An Uncertainty-Aware Hybrid CNN-ViT Framework for Explainable Ovarian Tumor Diagnosis*  
**Inspection Date:** 2026-12-13  
**Inspection Scripts:** [download_mmotu.py](../preprocessing/download_mmotu.py), [inspect_dataset.py](../preprocessing/inspect_dataset.py), [visualize_samples.py](../preprocessing/visualize_samples.py)

---

## 1. Dataset Source & Verification

- **Dataset Name:** Multi-Modality Ovarian Tumor Ultrasound (**MMOTU**) Dataset
- **Official Code & Dataset Repository:** [https://github.com/cv516Buaa/MMOTU_DS2Net](https://github.com/cv516Buaa/MMOTU_DS2Net)
- **Official Download Source (linked from official README):** Public Google Drive folder [`1c5n0fVKrM9-SZE1kacTXPt1pt844iAs1`](https://drive.google.com/drive/folders/1c5n0fVKrM9-SZE1kacTXPt1pt844iAs1?usp=sharing)
- **Clinical Origin:** Collected and annotated in cooperation with the Department of Gynecology and Obstetrics, Beijing Shijitan Hospital, Capital Medical University (with institutional ethics approval reported in the paper).

### Citation

```bibtex
@article{zhao2022mmotu,
  title={MMOTU: A Multi-Modality Ovarian Tumor Ultrasound Image Dataset for Unsupervised Cross-Domain Semantic Segmentation},
  author={Zhao, Qi and Lyu, Shuchang and Bai, Wenpei and Cai, Linghan and Liu, Binghao and Cheng, Guangliang and Sang, Meijing and Yang, Xiubo and Chen, Min and Chen, Lijiang},
  journal={Pattern Recognition},
  year={2022},
  note={arXiv:2207.06799}
}
```

### License & Research-Use Conditions

- **Dataset License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**) as distributed on public open-access research mirrors and referenced in academic publications (allows research/adaptation with attribution).
- **Official Code Repository License:** Apache License 2.0 (`cv516Buaa/MMOTU_DS2Net/LICENSE`).
- **Clinical Disclaimer:** Intended strictly for academic research and decision-support prototyping; not cleared for autonomous clinical diagnosis.

---

## 2. Download Status & Storage Organization

- **Status:** **Completed cleanly (`0` failures)** via unauthenticated public download (`gdown==6.5.2`) from the official repository's Google Drive link.
- **Preservation:** Original files are stored unmodified inside `dataset/raw/MMOTU/` (`6,565` files downloaded across `OTU_2d` and `OTU_3d`, plus `drive_manifest.json`). No large image files were duplicated; `dataset/processed/mmotu_catalog.csv` provides a lightweight unified index referencing `dataset/raw/MMOTU/`.

### Dataset Structure (`dataset/raw/MMOTU/`)

```text
dataset/raw/MMOTU/
├── drive_manifest.json          # Cached official Google Drive file IDs & paths
├── OTU_2d/                      # Standard 2D B-mode ultrasound (1,469 images)
│   ├── images/                  # 1,469 RGB .JPG files (1.JPG .. 1469.JPG)
│   ├── annotations/             # 4,407 .PNG files (1,469 semantic RGB, 1,469 _binary, 1,469 _binary_binary)
│   ├── train.txt                # 1,000 sample IDs
│   ├── val.txt                  # 469 sample IDs
│   ├── train_cls.txt            # 1,000 filename -> class_id (0..7)
│   └── val_cls.txt              # 469 filename -> class_id (0..7)
└── OTU_3d/                      # Contrast-Enhanced Ultrasound / OTU_CEUS (170 images)
    ├── images/                  # 170 RGB .JPG files (1.JPG .. 170.JPG)
    ├── annotations/             # 510 .PNG files (170 semantic RGB, 170 _binary, 170 _binary_binary)
    ├── train.txt                # 70 sample IDs
    ├── val.txt                  # 100 sample IDs
    ├── trainval.txt             # 170 sample IDs
    ├── train_cls.txt            # 70 filename -> class_id (0..7)
    └── val_cls.txt              # 100 filename -> class_id (0..7)
```

---

## 3. Quantitative Dataset Summary

### Total Images & Masks

| Subset | Modality | Total Images | Format / Mode | Binary Masks (`*_binary.PNG`) | Semantic RGB Masks (`*.PNG`) | Auxiliary Masks (`*_binary_binary.PNG`) | Classification Labels |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `OTU_2d` | 2D Ultrasound | **1,469** | `.JPG` / `RGB` | **1,469** (`{0, 1}`) | **1,469** | 1,469 | **1,469** (`1,000` train, `469` val) |
| `OTU_3d` (`OTU_CEUS`) | Contrast-Enhanced US | **170** | `.JPG` / `RGB` | **170** (`{0, 1}`) | **170** | 170 | **170** (`70` train, `100` val) |
| **Combined** | **Multi-Modality** | **1,639** | `.JPG` / `RGB` | **1,639** | **1,639** | **1,639** | **1,639** |

### Class Distribution (Verified from `train_cls.txt`, `val_cls.txt`, and Semantic Mask Palettes)

| Class ID | Class Name | Palette RGB | `OTU_2d` Train | `OTU_2d` Val | `OTU_2d` Total | `OTU_3d` Train | `OTU_3d` Val | `OTU_3d` Total |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | Chocolate Cyst | `(64, 0, 0)` | 226 | 110 | **336** | 18 | 17 | **35** |
| `1` | Serous Cystadenoma | `(0, 64, 0)` | 153 | 66 | **219** | 16 | 24 | **40** |
| `2` | Teratoma | `(0, 0, 64)` | 228 | 108 | **336** | 11 | 21 | **32** |
| `3` | Theca Cell Tumor | `(64, 0, 64)` | 57 | 31 | **88** | 14 | 17 | **31** |
| `4` | Simple Cyst | `(64, 64, 0)` | 47 | 19 | **66** | 4 | 14 | **18** |
| `5` | Normal Ovary | `(64, 64, 64)` | 180 | 87 | **267** | 0 | 0 | **0** |
| `6` | Mucinous Cystadenoma | `(0, 128, 0)` | 71 | 33 | **104** | 2 | 3 | **5** |
| `7` | High Grade Serous Cystadenoma | `(0, 0, 128)` | 38 | 15 | **53** | 5 | 4 | **9** |
| **Total** | — | — | **1,000** | **469** | **1,469** | **70** | **100** | **170** |

### Image Dimensions

- **`OTU_2d`:** `859` unique resolutions. Width ranges from **`302` to `1,135` px** (median `948.0` px); height ranges from **`266` to `794` px** (median `537.0` px). Most frequent sizes cluster around `958x534` (`26`), `958x533` (`20`), and `958x535` (`20`).
- **`OTU_3d`:** `154` unique resolutions. Width ranges from **`330` to `888` px** (median `553.0` px); height ranges from **`218` to `657` px** (median `552.0` px).

---

## 4. Integrity, Missing Files, Duplicates & Metadata Checks

- **Corrupted Files:** `0` across all `1,639` images and `3,278` primary binary/semantic masks.
- **Missing Masks / Orphan Masks:** `0` missing binary masks, `0` missing semantic masks, `0` orphan masks.
- **Missing Labels / Split Overlaps:** `0` missing classification labels, `0` missing images referenced in `*_cls.txt`, `0` overlap between `train_cls.txt` and `val_cls.txt`.
- **Image–Mask Correspondence:** `0` dimension mismatches, `0` empty binary masks, and `0` mismatches between `*_cls.txt` class IDs and semantic RGB mask palettes.
- **Exact Duplicates (SHA-256):** `0` exact duplicate files within `OTU_2d`, within `OTU_3d`, or across `OTU_2d` vs. `OTU_3d`.
- **Near-Duplicates (64-bit dHash Hamming Distance $\le 4$):**
  - `OTU_2d`: **`195`** near-duplicate pairs detected (including `dHash` distance `0` pairs such as `1032.JPG`–`1104.JPG`, `1196.JPG`–`1197.JPG`, `120.JPG`–`122.JPG`, `1268.JPG`–`1269.JPG`, and `1290.JPG`–`1291.JPG`–`1292.JPG`).
  - `OTU_3d`: **`47`** near-duplicate pairs detected (consistent with multi-frame extraction from CEUS video sequences).
- **Patient Identifiers:** **Not available.** Filenames use anonymized sequential integers (`1.JPG`–`1469.JPG`), and label files contain only image filenames and integer class IDs without patient or exam IDs.

---

## 5. Limitations & Implications for Modeling

1. **Absence of Patient IDs & Sequential Near-Duplicates:** Without patient/exam IDs, splitting individual images randomly risks placing adjacent frames from the same scan (seen in the `195` `OTU_2d` and `47` `OTU_3d` near-duplicate pairs) across train/validation/test sets. Before training, we must cluster near-duplicate pairs (`dHash <= 4`) into connected components so every near-duplicate group stays strictly in a single split.
2. **Severe Class Imbalance:** In `OTU_2d`, majority classes (`Chocolate_Cyst`: 336, `Teratoma`: 336) are over **6x larger** than the malignant/minority class (`High_Grade_Serous_Cystadenoma`: 53). `OTU_3d` omits `Normal_Ovary` (`0` samples) and has only `5` `Mucinous_Cystadenoma` and `9` `High_Grade_Serous_Cystadenoma` samples. Training must use class-weighted loss, stratified group splits, and macro/per-class metrics.
3. **Diagnostic Artifacts in Ultrasound Scans:** Visual inspection ([mmotu_class_examples_grid.png](../results/figures/mmotu_class_examples_grid.png), [mmotu_segmentation_overlays.png](../results/figures/mmotu_segmentation_overlays.png)) reveals sonographer measurement calipers, text labels (`CY`, `LOV`, Chinese measurement boxes), UI cursors, and annotation arrows burned into raw images. Explainability (Grad-CAM++, ViT Attention Rollout, SHAP) will be essential to verify the Hybrid CNN-ViT attends to lesion morphology rather than scanner overlays.
4. **Heterogeneous Aspect Ratios:** Because raw scans span `302–1135 px` width and `218–794 px` height, preprocessing should evaluate aspect-preserving padding vs. direct resizing to `224x224` so lesion geometry is not distorted.

---

## 6. Generated Inspection Artifacts

- **Unified Catalog:** [mmotu_catalog.csv](../dataset/processed/mmotu_catalog.csv)
- **Class Distribution Table:** [mmotu_class_distribution.csv](../results/tables/mmotu_class_distribution.csv)
- **Machine-Readable Inspection Report:** [mmotu_inspection_report.json](../results/tables/mmotu_inspection_report.json)
- **Visualizations:**
  - [mmotu_class_distribution.png](../results/figures/mmotu_class_distribution.png)
  - [mmotu_class_examples_grid.png](../results/figures/mmotu_class_examples_grid.png)
  - [mmotu_segmentation_overlays.png](../results/figures/mmotu_segmentation_overlays.png)

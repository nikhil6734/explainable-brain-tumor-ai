# Datasets Documentation

Large raw datasets are excluded from version control (`.gitignore`). Use `backend/utils/download_datasets.py` to download and prepare the exact datasets used in this project.

## 1. Classification Dataset (4-Class Brain Tumor MRI)

- **Source**: [Cayanaaa/BrainTumorDatasets (multiclass)](https://huggingface.co/datasets/Cayanaaa/BrainTumorDatasets) on Hugging Face, derived from [Masoud Nickparvar's Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (which combines Figshare, SARTAJ, and Br35H).
- **License**: CC0-1.0
- **Classes (4)**: `Glioma`, `Meningioma`, `No Tumor`, `Pituitary`
- **Total Images**: 7,023 (`5,712` Training + `1,311` Testing)
- **Splits Used in Training**:
  - `Training` (`5,712`) is split deterministically with `StratifiedShuffleSplit` (`seed=42`) into **Train (85% = 4,855)** and **Validation (15% = 857)**.
  - `Testing` (`1,311`) is kept strictly held out for final evaluation.
- **Download Command**:
  ```bash
  python -m backend.utils.download_datasets --task classification --clean
  ```

## 2. Segmentation Dataset (2D Brain Tumor MRI + Binary Masks)

- **Source**: [Jun Cheng Brain Tumor Dataset — Figshare DOI: 10.6084/m9.figshare.1512427](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427)
- **Modality**: 2D T1-weighted contrast-enhanced MRI (`.mat` HDF5 files, `512 × 512` in-plane resolution)
- **Fields Extracted**: `cjdata.image`, `cjdata.tumorMask` (binary tumor mask), `cjdata.PID` (patient ID), and `cjdata.label`
- **Subset Used**: Parts 1 & 2 (`1,532` slices with ground-truth tumor masks; all 4 parts contain `3,064` slices across `233` patients).
- **Splitting Strategy**: Patient-level `GroupShuffleSplit` on `patient_id` (`70%` train / `15%` validation / `15%` test) so slices from the same patient never cross splits.
- **Download Command**:
  ```bash
  python -m backend.utils.download_datasets --task segmentation --figshare-parts 1 2
  ```

## 3. Sample Test Images

- `data/samples/`: 8 held-out test MRI scans (2 per class: `glioma`, `meningioma`, `notumor`, `pituitary`) copied from `Testing/` for smoke testing API inference.

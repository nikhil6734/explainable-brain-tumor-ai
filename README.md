# Explainable Brain Tumor Detection, Classification & Segmentation

An end-to-end deep learning medical-imaging project for **brain MRI tumor classification**, **Grad-CAM explainability**, and **2D U-Net tumor segmentation**, served through a **FastAPI** backend and **React** frontend.

> **Disclaimer:** This system is an AI research/educational tool and is not a substitute for professional medical diagnosis.

---

## Project Overview

Starting from the basic Flask classification script in [`shsarv/Machine-Learning-Projects`](https://github.com/shsarv/Machine-Learning-Projects/tree/main/BRAIN%20TUMOR%20DETECTION%20%5BEND%202%20END%5D), this project rebuilds and extends the pipeline into a modular, explainable system:

1. **4-Class Brain MRI Classification** (`Glioma`, `Meningioma`, `No Tumor`, `Pituitary`) using transfer learning (`ResNet50`, with `DenseNet121` and `EfficientNet-B0` supported in the comparison pipeline).
2. **Grad-CAM Explainability** using PyTorch forward/gradient hooks on the final convolutional block to highlight image regions influencing the classifier's decision.
3. **2D U-Net Tumor Segmentation** trained on clinically annotated binary tumor masks with patient-level data splitting, producing pixel-level tumor masks, overlays, and estimated tumor area in pixels.
4. **FastAPI + React Web App** with `/health`, `/analyze`, `/classify`, and `/segment` endpoints, interactive segmentation view switching (`Original`, `Mask`, `Overlay`), and proper loading/error handling.
5. **Docker Compose Setup** packaging both backend and frontend services.

---

## Architecture

```text
                     ┌──────────────────┐
                     │  React Frontend  │
                     └────────┬─────────┘
                              │ HTTP (POST /analyze)
                              ▼
                     ┌──────────────────┐
                     │  FastAPI Backend │
                     └────────┬─────────┘
                              │
             ┌────────────────┼────────────────┐
             ▼                ▼                ▼
      Classification      Grad-CAM        Segmentation
        (ResNet50)      (layer4[-1])        (2D U-Net)
             │                │                │
             └────────────────┼────────────────┘
                              ▼
                  Unified JSON Analysis Result
        (Prediction, Confidence, Probabilities, Grad-CAM,
            Mask, Overlay, Tumor Pixel Area, Disclaimer)
```

---

## Project Structure

```text
.
├── backend/
│   ├── main.py                      # FastAPI application entrypoint
│   ├── config.py                    # Environment-driven settings (no hardcoded paths)
│   ├── requirements.txt
│   ├── api/
│   │   ├── routes.py                # /health, /analyze, /classify, /segment
│   │   └── schemas.py               # Pydantic response models
│   ├── ml/
│   │   ├── pipeline.py              # Unified Classification + Grad-CAM + U-Net orchestrator
│   │   ├── preprocessing/
│   │   │   ├── classification.py    # MRI RGB normalization & augmentation
│   │   │   └── segmentation.py      # Synchronized MRI + binary mask transforms
│   │   ├── classification/
│   │   │   ├── dataset.py           # Stratified split dataset loader
│   │   │   ├── model.py             # ResNet50 / DenseNet121 / EfficientNet-B0 builders
│   │   │   ├── train.py             # Training & artifact generation
│   │   │   ├── evaluate.py          # Metrics, confusion matrix, ROC & learning curves
│   │   │   ├── compare.py           # Multi-model comparison & best-model selection
│   │   │   ├── gradcam.py           # PyTorch hook-based Grad-CAM
│   │   │   └── predict.py           # Classification + Grad-CAM inference service
│   │   └── segmentation/
│   │       ├── dataset.py           # Patient-level GroupShuffleSplit loader
│   │       ├── unet.py              # 2D U-Net + DiceBCELoss + Dice/IoU metrics
│   │       ├── train.py             # U-Net training & evaluation script
│   │       └── predict.py           # Mask, contour overlay, and pixel area inference
│   ├── models/                      # Saved checkpoints (.pth, gitignored)
│   └── utils/
│       ├── download_datasets.py     # Public dataset downloader & extractor
│       ├── image_encoding.py        # Base64 PNG serialization
│       └── seed.py                  # Deterministic seeding
├── frontend/                        # React + Vite interface
├── notebooks/                       # Training, comparison, and segmentation notebooks
├── data/                            # Dataset docs and sample MRI scans
├── artifacts/                       # Saved training curves, confusion matrix, ROC, U-Net samples
├── tests/                           # Pytest ML & FastAPI tests
├── Dockerfile                       # Backend container
├── docker-compose.yml               # Backend + Frontend multi-container setup
└── .env.example
```

---

## Datasets

See [data/README.md](data/README.md) for full download instructions.

- **Classification (`Cayanaaa/BrainTumorDatasets` — multiclass config on Hugging Face, derived from Masoud Nickparvar's Kaggle Brain Tumor MRI Dataset):**
  - **Total dataset:** 7,023 MRI images across 4 classes (`Glioma`, `Meningioma`, `No Tumor`, `Pituitary`).
  - **Preprocessing:** Converted to RGB, resized to `224 × 224`, normalized with ImageNet mean/std, with training augmentations limited to horizontal flips, `±15°` rotation, and mild brightness/contrast jitter.
  - **Full-Dataset Split Used for Active Checkpoint:** Entire `Training` split (`5,712`) divided deterministically via `StratifiedShuffleSplit` into `4,855` training and `857` validation images, evaluated on all `1,311` held-out `Testing` images.
- **Segmentation ([Jun Cheng Brain Tumor Dataset, Figshare DOI: 10.6084/m9.figshare.1512427](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427)):**
  - **Format:** 2D T1-weighted contrast-enhanced MRI slices (`512 × 512`) with `cjdata.tumorMask` binary masks and `cjdata.PID` patient IDs.
  - **Extracted Dataset:** Parts 1 & 2 (`1,532` slices across `163` unique patients).
  - **Full Patient-Level Split Used for Active Checkpoint:** All `1,532` slices partitioned via `GroupShuffleSplit` on `patient_id` (`1,098` train / `208` val / `226` test) at `128 × 128` resolution so slices from the same patient never cross splits.

---

## Models & Explainability

- **ResNet50 (Classification Baseline):** Pretrained ImageNet backbone with `layer4` and a custom `512`-unit `ReLU` + `Dropout(0.4)` head fine-tuned via `AdamW` and class-weighted cross-entropy loss. Residual skip connections mitigate vanishing gradients and preserve spatial features for Grad-CAM.
- **DenseNet121 (Comparison Architecture):** Supported in [`backend/ml/classification/model.py`](backend/ml/classification/model.py) and [`backend/ml/classification/compare.py`](backend/ml/classification/compare.py) for feature-reuse comparison (`Macro F1` selection criterion). *Not trained in this CPU run; marked unavailable rather than fabricated.*
- **Grad-CAM:** Extracts activations and gradients from `model.layer4[-1]` during inference, computes channel-wise global-average-pooled gradient weights, applies `ReLU`, and overlays the normalized heatmap onto the original MRI scan.
- **2D U-Net (Segmentation):** Symmetric 4-level encoder–decoder with skip connections (`base_channels=32`), trained with combined `0.5 * BCEWithLogitsLoss + 0.5 * SoftDiceLoss`.

---

## Evaluation Results

All metrics below are measured directly on the held-out test sets after full-dataset training (no fabricated numbers):

### Classification (Test Set: All 1,311 Held-Out MRI Scans)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | OvR ROC-AUC | Status |
|---|---|---|---|---|---|---|
| **ResNet50** (4 epochs, full 4,855 train / 857 val / 1,311 test) | 0.9733 | 0.9728 | 0.9719 | 0.9722 | 0.9956 | Trained & Active |
| **DenseNet121** | — | — | — | — | — | Not trained (script ready in `compare.py`) |

Generated plots:
- [`artifacts/classification/training_curves.png`](artifacts/classification/training_curves.png)
- [`artifacts/classification/confusion_matrix.png`](artifacts/classification/confusion_matrix.png)
- [`artifacts/classification/roc_curve.png`](artifacts/classification/roc_curve.png)

![ResNet50 Training Curves](artifacts/classification/training_curves.png)
![ResNet50 Confusion Matrix](artifacts/classification/confusion_matrix.png)
![ResNet50 ROC Curve](artifacts/classification/roc_curve.png)

### Segmentation (Held-Out Patient Split: 226 MRI Slices)

| Model | Dice Score | IoU (Jaccard) | Loss (Dice + BCE) | Resolution |
|---|---|---|---|---|
| **2D U-Net** (10 epochs, full 1,532 slices, 163 patients, `base_channels=32`) | 0.5831 | 0.4937 | 0.3155 | 128 × 128 |

Generated plots:
- [`artifacts/segmentation/training_curves.png`](artifacts/segmentation/training_curves.png)
- [`artifacts/segmentation/sample_predictions.png`](artifacts/segmentation/sample_predictions.png)

![U-Net Training Curves](artifacts/segmentation/training_curves.png)
![U-Net Sample Predictions](artifacts/segmentation/sample_predictions.png)

---

## Running Locally

### 1. Backend Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r backend/requirements.txt
```

*(Optional — retrain on full dataset with a GPU)*:
```bash
python -m backend.utils.download_datasets --task all
python -m backend.ml.classification.compare --archs resnet50 densenet121 --epochs 10
python -m backend.ml.segmentation.train --epochs 20 --image-size 256 --base-channels 32
```

Start FastAPI:
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### 2. Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

### 3. Running Tests

```bash
pytest tests/ -v
```

### 4. Docker Compose

```bash
docker compose up --build
```

- Frontend: `http://localhost:3000`
- Backend API: `http://localhost:8000/docs`

---

## Limitations

- **Research/Educational Tool Only:** Predictions, Grad-CAM heatmaps, and segmentation masks must never be used for clinical diagnosis or treatment planning.
- **Compute Constraints:** Trained on CPU (`128 × 128` U-Net input resolution and `top_block` ResNet50 fine-tuning); higher U-Net resolution (`256 × 256`) and longer multi-model comparisons are supported via CLI flags on GPU.
- **2D Area vs. Physical Volume:** Tumor area is reported in **2D pixels** on the uploaded image because standard `.jpg`/`.png` uploads lack volumetric voxel spacing (`mm³`).
- **Modality & Domain Generalization:** Models were trained on curated 2D MRI slices and may not generalize to other imaging modalities (CT, PET) or external scanner protocols.

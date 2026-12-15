# Pneumonia Detection from Chest X-Rays

Deep learning pipeline for detecting pneumonia from chest X-ray images, built on the
[RSNA Pneumonia Detection Challenge](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge) dataset.

**Live demo:** https://pneumonia-detection-mlp.streamlit.app/

## Project Overview

- **Task**: 3-class classification (Normal / No Lung Opacity–Not Normal / Lung Opacity) from chest X-ray DICOM images
- **Model**: DenseNet121 (transfer learning, ImageNet-pretrained), fully fine-tuned
- **Model selection**: Lung Opacity F2 score, not accuracy (see [Key Technical Decisions](#key-technical-decisions))
- **Explainability**: hand-written Grad-CAM, checked against radiologist bounding boxes (see [Explainability](#explainability-grad-cam))
- **Deployment**: Streamlit app for interactive demo, FastAPI service for other software to call (see [API](#api))

## Results

Held-out **test set** (4,003 patients), never used for training or model selection:

| Metric | Validation | Test |
|---|---|---|
| Lung Opacity F2 (selection metric) | 0.744 | **0.737** |
| Lung Opacity recall | 0.845 | **0.831** |
| Normal recall | 0.890 | **0.911** |
| ROC-AUC: Normal | 0.953 | **0.954** |
| ROC-AUC: Lung Opacity | 0.888 | **0.885** |
| ROC-AUC: No Opacity / Not Normal | 0.819 | **0.816** |

- Only **3.4%** of pneumonia (Lung Opacity) cases are misclassified as Normal; **96.6%** are flagged as abnormal.
- **87.5%** of all abnormal X-rays (both abnormal classes) are flagged as abnormal.
- The val → test drop is under 0.01 F2, so the model generalises rather than fitting quirks of the validation set.

**Known limitations**
- The two abnormal classes are often confused with each other: 40% of No Opacity/Not Normal cases are predicted
  Lung Opacity, which is why Lung Opacity precision is only 0.51. Both are abnormal lungs and can look similar on X-ray.
- 17% of No Opacity/Not Normal cases are predicted Normal. This is the costliest real miss.
- Overall accuracy (0.68) understates the model, because it counts swaps between the two abnormal classes as full errors.

Figures: `outputs/figures/` (confusion matrices, ROC curves, strategy comparison, loss curves).
Raw numbers: `outputs/metrics/val_metrics.json`, `test_metrics.json`, `phase4_histories.json`.

## Explainability (Grad-CAM)

Grad-CAM heatmaps on DenseNet121's last conv block (7×7), implemented by hand in `src/gradcam.py`.
I verified it two ways: the re-implemented forward pass reproduces the model's logits exactly, and Grad-CAM
matches classic CAM to within 4e-7, which it should because DenseNet ends in global-average-pool + one Linear layer.

**Does the model look at the opacity?** The model never saw a bounding box during training; it learned from class labels only.
I checked its Lung Opacity heatmaps against RSNA's radiologist boxes on all 902 val Lung Opacity patients:

| Metric | Value | Chance level |
|---|---|---|
| Heat inside the boxes | 25.8% | 12.4% (box area) |
| Median lift (heat share ÷ box area) | **2.21** | 1.0 |
| Pointing game (hottest pixel inside a box) | **37.7%** | 12.4% |

- **Caught pneumonia is driven by the lungs, not by shortcuts:** only 1% of correctly predicted cases peak off-anatomy
  (on the image border).
- **Missed pneumonia comes in two kinds.** About 70% of misses look near the right place but the opacity is small:
  missed boxes cover 6% of the image vs 13.5% for caught ones. About 30% never find the opacity.
- **Known confound:** when the model finds no opacity, the leftover Lung Opacity evidence often sits on the "PORTABLE"
  or laterality text marker. Portable films come from sicker patients, so the text correlates with pneumonia.
  This association is weak and doesn't drive positive predictions, but it is a reason to validate on another hospital's data.
- When Lung Opacity is predicted as No Opacity/Not Normal, the heat is usually still on the opacity: the model finds
  the abnormality and picks the wrong abnormal label.

Figures: `outputs/figures/gradcam_*.png`. Numbers: `outputs/metrics/gradcam_localization_val.json` / `.csv`.

## Motivation

This project explores medical image classification end-to-end:
from raw DICOM handling and class imbalance, through model training and honest model selection, to explainability and deployment.
The RSNA dataset was chosen over more commonly used chest X-ray datasets (e.g. Kaggle's Paul Mooney set)
specifically for its DICOM format, bounding-box annotations, and clinical provenance.

## Project Structure
```
├── data/
│   ├── raw/            # untouched kagglehub download (gitignored)
│   ├── processed/       # patient-level resolved labels (labels.csv)
│   ├── splits/          # stratified train/val/test patientId splits
│   └── cache/           # preprocessed .npy images for fast loading (gitignored)
├── notebooks/
│   ├── 01_explore_data.ipynb          # EDA, label resolution, stratified split
│   ├── 02_dataset_pipeline.ipynb      # DICOM Dataset class, transforms, caching
│   ├── 03_model_training.ipynb        # DenseNet121, frozen/fine-tune/progressive comparison by LO F2
│   ├── 04_evaluation_metrics.ipynb    # confusion matrix, classification report, ROC/AUC, final test
│   ├── 05_gradcam_explainability.ipynb  # Grad-CAM, per-class gallery, bounding-box localisation check
│   └── 06_visualize_predictions.ipynb   # train-serve parity check for the app pipeline, prediction preview
├── src/
│   ├── preprocessing.py   # label mapping, patient-level label resolution, caching, transforms
│   ├── dataset.py         # DICOM-aware PyTorch Dataset (cache-enabled)
│   ├── utils.py           # kagglehub path resolution
│   ├── model.py           # DenseNet121 w/ freeze/fine-tune toggle
│   ├── train.py           # epoch loops, per-class recall + LO F2, best-epoch checkpointing, early stopping
│   ├── evaluate.py        # predictions, metrics, confusion matrix + ROC plots
│   ├── gradcam.py         # hand-written Grad-CAM (no hooks), CAM cross-check, box-localisation metrics, overlays
│   └── inference.py       # single-image inference for the app: upload reading, training-identical preprocessing, model download + SHA-256 check
├── configs/
│   └── config.yaml
├── app/
│   ├── streamlit_app.py   # Streamlit demo: upload → prediction + confidence, X-ray beside Grad-CAM
│   └── requirements.txt   # slim CPU-only dependencies for the deployed app
├── api/
│   ├── main.py            # FastAPI service: /predict, /health, model loaded once at startup
│   ├── uploads.py         # upload checks: file type from content, size, unsupported images -> clear 4xx errors
│   ├── schemas.py         # response models (the JSON contract)
│   ├── settings.py        # configuration from environment variables
│   └── requirements-api.txt   # API dependencies (without torch)
├── tests/
│   ├── test_api.py        # API tests (pytest + FastAPI TestClient)
│   └── requirements-test.txt
├── models/     # saved checkpoints (gitignored)
└── outputs/    # figures and metrics for writeup
```

## Dataset

RSNA Pneumonia Detection Challenge dataset (~26,684 training DICOMs), downloaded via
`kagglehub` at runtime. It's not committed to this repo because of its size. To reproduce:

```python
from src.utils import get_raw_dir
RAW_DIR = get_raw_dir()
```

You'll need to accept the competition rules on Kaggle and have your Kaggle API credentials
configured for `kagglehub` to authenticate.

## Key Technical Decisions

- **3-class over binary**: RSNA's detailed class CSV distinguishes `Normal` from
  `No Lung Opacity / Not Normal`. Both map to `Target=0` in the binary scheme, but they are
  clinically distinct, so 3-class classification keeps that distinction.
- **`pd.concat` over `pd.merge` for label joining**: a naive merge on `patientId` inflated
  row count (30,227 → 37,629) because of duplicate patientIds across both CSVs (multi-box
  patients). Both CSVs are row-aligned by construction, so `pd.concat` on columns was
  the correct, leak-free approach.
- **Patient-level stratified split**: a manual 70/15/15 train/val/test split by `patientId`,
  stratified by class, since the dataset provides no official validation split.
- **Cache preprocessed images**: DICOM decoding is expensive, so each image is decoded and
  resized once, then cached as `.npy`. This avoids repeating the decode cost every epoch.
- **ImageNet-pretrained backbone**: grayscale X-rays are replicated to 3 channels and
  normalized with ImageNet mean/std to work with a pretrained DenseNet121.
- **Class-weighted loss**: `CrossEntropyLoss` weighted by inverse class frequency
  (Normal 33% / No Opacity 44% / Lung Opacity 23%) so the minority pneumonia class isn't ignored.
- **Model selection: accuracy → recall → F2.** This was the most important correction in the project:
  - Accuracy picked the wrong model at first: it rewards getting the large No Opacity class right
    more than catching pneumonia.
  - Switching to Lung Opacity *recall* exposed a second trap. A frozen-backbone epoch "won" with
    0.83 recall while catching only 26% of No Opacity cases. It was over-predicting pneumonia, which recall alone rewards.
  - The final criterion is **Lung Opacity F2**, which weights recall ~4× over precision. It still prioritises
    catching pneumonia but can't be gamed by flooding the positive class.
- **Best-epoch checkpointing + early stopping**: an early version saved the *final* epoch's weights, not
  the best. `train_model()` now keeps the best-F2 epoch, saves it, restores it at the end, and stops
  after 3 epochs without improvement. Fine-tune's val loss starts rising after epoch 6 while train
  loss keeps falling; early stopping and the epoch-7 checkpoint guard against that overfitting.
- **Seeded, fair strategy comparison**: unseeded runs varied by more than the gap between strategies,
  so all runs are seeded (`SEED = 42`), and fine-tune and progressive unfreezing get the same epoch budget.
  Final val LO F2: full fine-tune **0.744**, progressive unfreeze 0.712, frozen 0.703.
- **Test set touched once**: every decision was made on validation. The test split was evaluated
  exactly once, after the model was locked.

## Setup

```bash
conda create -n pneumonia python=3.10
conda activate pneumonia
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # CUDA build
pip install -r requirements.txt
pip install ipykernel   # to run the notebooks in VS Code / Jupyter
```

## Usage

Run notebooks in order (`01` → `06`) for the full pipeline walkthrough, or import directly
from `src/` for reusable pipeline code.

**Run the app locally** (from the repo root):

```bash
streamlit run app/streamlit_app.py
```

If `models/model_finetune.pt` isn't there, the app downloads it from the GitHub Release on first start
and checks its SHA-256, so the app always runs the exact checkpoint the metrics above describe.

## API

A FastAPI service in `api/` exposes the model to other software. It imports all model logic from `src/`,
so it gives the same predictions as the Streamlit app (checked in `tests/test_api.py`).

```bash
python -m pip install -r api/requirements-api.txt -r tests/requirements-test.txt
python -m uvicorn api.main:app --no-access-log      # then open http://localhost:8000/docs
python -m pytest tests -v
```

| Endpoint | What it does |
|---|---|
| `POST /predict` | Takes one DICOM, PNG or JPG (multipart field `file`). Returns `pred_name`, `confidence`, `probs`, `peak_on_border`, `xray_png_base64`, `gradcam_png_base64` |
| `GET /health` | Reports that the model is loaded, and the SHA-256 of the checkpoint in use |

- **Errors:** 400 empty file, 413 too large, 415 wrong file type, 422 unreadable or unsuitable
  (damaged, blank, multi-frame DICOM, 16-bit PNG).
- **`peak_on_border`:** true when the heatmap peaks on the image border, a sign the model may be reacting to a text
  marker and not the lungs (see [Explainability](#explainability-grad-cam)).
- **Settings** (environment variables): `MODEL_PATH`, `MODEL_URL`, `MODEL_SHA256`, `DEVICE`, `MAX_UPLOAD_MB`,
  `MAX_MEGAPIXELS`, `CORS_ORIGINS`, `LOG_LEVEL`. Defaults are in `api/settings.py`.
- **Privacy:** uploads are not kept (files over 1 MB pass through a temporary file that is deleted after the request),
  and filenames are never logged because they can contain patient names.
- **Not checked:** whether the image is actually a frontal chest X-ray. The model returns a class for any picture.

## Status

- ✅ **Phase 1**: Dataset setup, EDA, label resolution, stratified split
- ✅ **Phase 2**: DICOM dataset pipeline, transforms, augmentation, caching, bbox validation
- ✅ **Phase 3**: Model architecture, freeze/fine-tune/progressive-unfreeze comparison
- ✅ **Phase 4**: F2-based model selection, best-epoch checkpointing, early stopping, evaluation (confusion matrix, ROC/AUC, final test)
- ✅ **Phase 5**: Grad-CAM explainability, verified against CAM, bounding-box localisation check (lift 2.2×, pointing game 3×)
- ✅ **Phase 6**: Streamlit app (DICOM/PNG/JPG upload → prediction + Grad-CAM), train-serve parity check, deployed on Streamlit Community Cloud
- ✅ **Phase 7**: FastAPI service (`/predict`, `/health`), upload validation, request logging, tests

## Demo

**Live app:** [pneumonia-detection-mlp.streamlit.app](https://pneumonia-detection-mlp.streamlit.app/)

![App pipeline preview](outputs/figures/app_pipeline_preview_val.png)

Upload a frontal chest X-ray (DICOM, PNG or JPG) to get the predicted class with the model's confidence,
and the X-ray side by side with its Grad-CAM heatmap.

**Deployment decisions**
- **Train-serve parity:** the app's preprocessing (`src/inference.py`) reproduces the training pipeline step for step.
  `notebooks/06` confirms it on 100 val patients: tensor difference 0.0, probability difference 0.0.
- **Model hosting:** checkpoints are gitignored. The deployed app fetches `model_finetune.pt` (28 MB) from a GitHub Release
  and verifies its SHA-256 before loading.
- **CPU-only build:** `app/requirements.txt` installs CPU PyTorch; the default CUDA build is ~2 GB and the cloud host has no GPU.
- **Not a medical device:** this is a portfolio demo and must not be used for diagnosis.
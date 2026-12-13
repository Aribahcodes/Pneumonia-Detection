# Pneumonia Detection from Chest X-Rays

Deep learning pipeline for detecting pneumonia from chest X-ray images, built on the
[RSNA Pneumonia Detection Challenge](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge) dataset.

## Project Overview

- **Task**: 3-class classification (Normal / No Lung Opacity–Not Normal / Lung Opacity) from chest X-ray DICOM images
- **Model**: DenseNet121 (transfer learning, ImageNet-pretrained), fully fine-tuned
- **Model selection**: Lung Opacity F2 score, not accuracy (see [Key Technical Decisions](#key-technical-decisions))
- **Explainability**: Grad-CAM visualizations for clinically meaningful predictions
- **Deployment**: Streamlit app for interactive demo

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
│   ├── 05_gradcam_explainability.ipynb
│   └── 06_visualize_predictions.ipynb
├── src/
│   ├── preprocessing.py   # label mapping, patient-level label resolution, caching, transforms
│   ├── dataset.py         # DICOM-aware PyTorch Dataset (cache-enabled)
│   ├── utils.py           # kagglehub path resolution
│   ├── model.py           # DenseNet121 w/ freeze/fine-tune toggle
│   ├── train.py           # epoch loops, per-class recall + LO F2, best-epoch checkpointing, early stopping
│   ├── evaluate.py        # predictions, metrics, confusion matrix + ROC plots
│   └── gradcam.py         # (Phase 5)
├── configs/
│   └── config.yaml
├── app/
│   └── streamlit_app.py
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

## Status

- ✅ **Phase 1**: Dataset setup, EDA, label resolution, stratified split
- ✅ **Phase 2**: DICOM dataset pipeline, transforms, augmentation, caching, bbox validation
- ✅ **Phase 3**: Model architecture, freeze/fine-tune/progressive-unfreeze comparison
- ✅ **Phase 4**: F2-based model selection, best-epoch checkpointing, early stopping, evaluation (confusion matrix, ROC/AUC, final test)
- ⬜ Phase 5: Grad-CAM explainability
- ⬜ Phase 6: Deployment (Streamlit app)

## Demo

_(Streamlit app link to be added after deployment)_
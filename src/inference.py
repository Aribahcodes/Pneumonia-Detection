"""Single-image inference: uploaded file -> prediction + Grad-CAM.

Used by app/streamlit_app.py and checked in notebooks/06_visualize_predictions.ipynb.

The most important rule here: an uploaded image must go through EXACTLY the
same preprocessing as the training images, or the app's predictions silently
drift from the reported metrics ("train-serve skew"). Training did:
    DICOM pixel_array (uint8, 1024x1024)
      -> PIL resize to 224x224                  (preprocessing.cache_image)
      -> replicate to 3 channels                (dataset.PneumoniaDataset)
      -> val_transform: ToTensor + ImageNet normalisation
`prepare_tensor` repeats those steps in the same order with the same functions.
Notebook 06 checks this numerically against PneumoniaDataset.
"""
import hashlib
import urllib.request
from io import BytesIO
from pathlib import Path

import numpy as np
import pydicom
import torch
from PIL import Image

from src.gradcam import CLASS_NAMES, MODEL_SIZE, compute_gradcam
from src.model import build_model
from src.preprocessing import val_transform

DICOM_SUFFIXES = {'.dcm', '.dicom'}
BORDER_FRAC = 0.15   # same 15% border as the Phase 5 shortcut check


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def sha256_of(path, chunk=1 << 20):
    """SHA-256 hex digest of a file, read in 1 MB chunks."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def ensure_model(path, url, expected_sha256=None):
    """Make sure the checkpoint exists at `path`, downloading it from `url` if not.

    Why: models/*.pt is gitignored, so a deployed app (Streamlit Cloud, a Docker
    container) starts without the model. It's hosted as a GitHub Release asset
    instead and fetched once on first start.

    The SHA-256 check guarantees the deployed app runs the exact checkpoint the
    reported metrics came from, not a truncated download or a different file.
    Downloads go to a temp file first, so a failed download never leaves a
    broken checkpoint behind.
    """
    path = Path(path)
    if path.exists():
        if expected_sha256 and sha256_of(path) != expected_sha256:
            raise ValueError(f'{path} exists but its SHA-256 does not match the expected checkpoint.')
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.part')
    try:
        urllib.request.urlretrieve(url, tmp)
        if expected_sha256 and sha256_of(tmp) != expected_sha256:
            raise ValueError(f'Downloaded file from {url} failed the SHA-256 check.')
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def load_inference_model(checkpoint_path, device, num_classes=3):
    """Rebuild DenseNet121 WITHOUT downloading ImageNet weights, then load the checkpoint."""
    model = build_model(num_classes, freeze_backbone=False, pretrained=False)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


# ---------------------------------------------------------------------------
# Reading uploads
# ---------------------------------------------------------------------------

def to_uint8(pixels, photometric='MONOCHROME2'):
    """Convert any grayscale array to uint8 with dark = air (MONOCHROME2).

    RSNA images are already uint8 and are returned UNCHANGED. That matters:
    re-scaling them would make app inputs differ from training inputs.
    Other DICOMs are often 12/16-bit, so they get min-max scaled to 0-255.
    MONOCHROME1 DICOMs store inverted intensities (bone dark), so they are flipped.
    """
    pixels = np.asarray(pixels)
    if pixels.ndim == 3:                       # RGB PNG/JPG -> grayscale
        pixels = np.asarray(Image.fromarray(pixels.astype(np.uint8)).convert('L'))
    if pixels.dtype != np.uint8:
        pixels = pixels.astype(np.float32)
        lo, hi = pixels.min(), pixels.max()
        pixels = ((pixels - lo) / max(hi - lo, 1e-8) * 255).round().astype(np.uint8)
    if photometric == 'MONOCHROME1':
        pixels = 255 - pixels
    return pixels


def read_upload(file_bytes, filename):
    """Bytes of an uploaded file -> (grayscale uint8 array, info dict).

    Accepts DICOM (.dcm/.dicom) and ordinary images (.png/.jpg/.jpeg).
    """
    suffix = Path(filename).suffix.lower()
    if suffix in DICOM_SUFFIXES:
        ds = pydicom.dcmread(BytesIO(file_bytes))
        photometric = getattr(ds, 'PhotometricInterpretation', 'MONOCHROME2')
        gray = to_uint8(ds.pixel_array, photometric)
        info = {'format': 'DICOM', 'photometric': photometric,
                'view': getattr(ds, 'ViewPosition', 'unknown')}
    else:
        img = Image.open(BytesIO(file_bytes))
        if img.mode.startswith(('I', 'F')):
            # 16-bit PNG: scale it like a 16-bit DICOM. convert('L') would clip every
            # value above 255 to white and wipe out the image.
            gray = to_uint8(np.asarray(img))
        else:
            gray = np.asarray(img.convert('L'))
        info = {'format': suffix.lstrip('.').upper(), 'photometric': 'n/a', 'view': 'unknown'}
    info['original_size'] = gray.shape
    return gray, info


# ---------------------------------------------------------------------------
# Preprocessing (must match training)
# ---------------------------------------------------------------------------

def prepare_tensor(gray, size=MODEL_SIZE):
    """uint8 grayscale (H, W) -> ((1, 3, 224, 224) model tensor, (224, 224) uint8 display image).

    Same steps, same functions as cache_image + PneumoniaDataset + val_transform.
    Note: non-square images get squashed to a square, as training images were
    square (1024x1024) and were never cropped.
    """
    resized = np.array(Image.fromarray(gray).resize((size, size)))   # == cache_image
    img_3ch = np.stack([resized] * 3, axis=-1)                       # == PneumoniaDataset
    tensor = val_transform(img_3ch).unsqueeze(0)                      # == val_transform
    return tensor, resized


# ---------------------------------------------------------------------------
# Predict + explain
# ---------------------------------------------------------------------------

def peak_on_border(cam, frac=BORDER_FRAC):
    """True if the heatmap's hottest pixel is in the outer `frac` border of the image.

    Phase 5 found that heat on the border (text markers, image edges) almost
    only happens when the model has NOT found an opacity, so the app uses it
    as a warning that the explanation is off-anatomy.
    """
    h, w = cam.shape
    r, c = np.unravel_index(np.argmax(cam), cam.shape)
    b_h, b_w = int(frac * h), int(frac * w)
    return bool(r < b_h or r >= h - b_h or c < b_w or c >= w - b_w)


def predict_image(model, tensor, device, explain_class=None):
    """Run the model on one prepared image.

    explain_class: which class the heatmap explains (None = the predicted class).
    Returns a dict with probabilities, the predicted class, the heatmap and
    the off-anatomy warning flag.
    """
    cams, preds, probs = compute_gradcam(model, tensor.to(device), target_classes=explain_class)
    pred = int(preds[0])
    target = pred if explain_class is None else int(explain_class)
    return {
        'probs': {name: float(p) for name, p in zip(CLASS_NAMES, probs[0])},
        'pred': pred,
        'pred_name': CLASS_NAMES[pred],
        'explained_class': CLASS_NAMES[target],
        'cam': cams[0],
        'peak_on_border': peak_on_border(cams[0]),
    }
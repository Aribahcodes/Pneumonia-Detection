"""Streamlit demo: upload a chest X-ray -> prediction + Grad-CAM.

Run from the repo root:
    streamlit run app/streamlit_app.py

All model logic lives in src/ (inference.py, gradcam.py); this file is UI only.
"""
import os
import sys
from pathlib import Path

# Streamlit puts app/ on the import path, not the repo root, so add the root for `src`
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st
import torch

from src.gradcam import overlay
from src.inference import ensure_model, load_inference_model, predict_image, prepare_tensor, read_upload

MODEL_PATH = ROOT / 'models' / 'model_finetune.pt'

# Where the deployed app gets the model (models/*.pt is gitignored).
# Override with the MODEL_URL environment variable if the release tag changes.
MODEL_URL = os.environ.get(
    'MODEL_URL',
    'https://github.com/Aribahcodes/Pneumonia-Detection/releases/download/v1.0/model_finetune.pt')
# SHA-256 of the final checkpoint (full fine-tune, epoch 7)
MODEL_SHA256 = '0beb0b2b214faf89fd0204f908cf28b8bae1369ad9270d40468c3a7fb1740e83'

st.set_page_config(page_title='Pneumonia Detection', layout='centered')


@st.cache_resource(show_spinner='Loading model...')
def get_model():
    """Download the checkpoint if needed, then load the model once per server process."""
    ensure_model(MODEL_PATH, MODEL_URL, MODEL_SHA256)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return load_inference_model(MODEL_PATH, device), device


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.title('Pneumonia Detection')
st.warning('**Disclaimer:** this is a student portfolio project, not a medical device. '
           'Do not use it for diagnosis or treatment decisions.')

try:
    model, device = get_model()
except Exception as e:  # no internet, wrong release URL, checksum mismatch
    st.error(f'Could not load the model: {e}')
    st.stop()

uploaded = st.file_uploader('Upload a chest X-ray (DICOM, PNG or JPG)',
                            type=['dcm', 'dicom', 'png', 'jpg', 'jpeg'])
if uploaded is None:
    st.stop()

try:
    gray, _ = read_upload(uploaded.getvalue(), uploaded.name)
except Exception as e:  # corrupt file, unsupported DICOM compression, etc.
    st.error(f'Could not read this file: {e}')
    st.stop()

tensor, display = prepare_tensor(gray)
result = predict_image(model, tensor, device)

# Prediction
confidence = result['probs'][result['pred_name']]
col_pred, col_conf = st.columns(2)
col_pred.metric('Prediction', result['pred_name'])
col_conf.metric('Confidence', f'{confidence:.0%}')

# X-ray and Grad-CAM side by side
col_img, col_cam = st.columns(2)
with col_img:
    st.image(display, caption='X-ray', width='stretch')
with col_cam:
    st.image(overlay(display / 255.0, result['cam']), caption='Grad-CAM: where the model looked',
             width='stretch')
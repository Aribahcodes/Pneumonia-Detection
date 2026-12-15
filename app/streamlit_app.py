"""Streamlit demo: upload a chest X-ray -> 3-class prediction + Grad-CAM overlay.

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

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

from src.gradcam import CLASS_NAMES, overlay
from src.inference import ensure_model, load_inference_model, predict_image, prepare_tensor, read_upload

MODEL_PATH = ROOT / 'models' / 'model_finetune.pt'

# Where the deployed app gets the model (models/*.pt is gitignored).
# Override with the MODEL_URL environment variable if the release tag changes.
MODEL_URL = os.environ.get(
    'MODEL_URL',
    'https://github.com/Aribahcodes/Pneumonia-Detection/releases/download/v1.0/model_finetune.pt')
# SHA-256 of the final checkpoint (full fine-tune, epoch 7). Guarantees the app
# runs the exact model the README metrics describe.
MODEL_SHA256 = '0beb0b2b214faf89fd0204f908cf28b8bae1369ad9270d40468c3a7fb1740e83'
SAMPLES_DIR = ROOT / 'app' / 'samples'      # optional: put demo images here (see README)
UPLOAD_TYPES = ['dcm', 'dicom', 'png', 'jpg', 'jpeg']

# Plain-language meaning of each class, shown under the prediction
CLASS_HELP = {
    'Normal': 'No abnormality found.',
    'No Opacity / Not Normal': 'Something abnormal, but not the lung opacity typical of pneumonia.',
    'Lung Opacity': 'A hazy region in the lung consistent with pneumonia.',
}

st.set_page_config(page_title='Pneumonia Detection with Grad-CAM', layout='wide')


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner='Loading model (first start downloads ~28 MB)...')
def get_model():
    """Download the checkpoint if needed, then load the model once per server process."""
    ensure_model(MODEL_PATH, MODEL_URL, MODEL_SHA256)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return load_inference_model(MODEL_PATH, device), device


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.header('Settings')
explain_choice = st.sidebar.selectbox(
    'Heatmap explains', ['Predicted class'] + CLASS_NAMES,
    help='Grad-CAM shows which regions pushed the model TOWARD this class.')
alpha = st.sidebar.slider('Heatmap opacity', 0.0, 1.0, 0.4, 0.05)

st.sidebar.markdown('---')
st.sidebar.markdown(
    '**Model:** DenseNet121, fully fine-tuned on the RSNA Pneumonia Detection Challenge '
    '(3 classes), selected by Lung Opacity F2.\n\n'
    '**Held-out test set:** Lung Opacity recall 0.83, F2 0.74; '
    'only 3.4% of pneumonia cases called Normal.\n\n'
    '**Explainability check:** the heatmap lands on radiologist-marked opacities '
    '2.2× more than chance.')

# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------

st.title('Pneumonia Detection from Chest X-rays')
st.caption('Portfolio demo, not a medical device. Do not use for diagnosis.')

try:
    model, device = get_model()
except Exception as e:  # no internet, wrong release URL, checksum mismatch
    st.error(f'Could not load the model: {e}\n\n'
             f'Expected `{MODEL_PATH.relative_to(ROOT)}` locally, or a download from `{MODEL_URL}`.')
    st.stop()

# Input: upload, or pick a bundled sample if app/samples/ has any
samples = sorted(p for p in SAMPLES_DIR.glob('*') if p.suffix.lower().lstrip('.') in UPLOAD_TYPES) \
    if SAMPLES_DIR.exists() else []

source = 'Upload'
if samples:
    source = st.radio('Image source', ['Upload', 'Sample image'], horizontal=True)

file_bytes, filename = None, None
if source == 'Upload':
    uploaded = st.file_uploader('Upload a frontal chest X-ray (DICOM, PNG or JPG)', type=UPLOAD_TYPES)
    if uploaded is not None:
        file_bytes, filename = uploaded.getvalue(), uploaded.name
else:
    choice = st.selectbox('Sample', samples, format_func=lambda p: p.name)
    file_bytes, filename = choice.read_bytes(), choice.name

if file_bytes is None:
    st.info('Upload an image to get a prediction and a Grad-CAM heatmap.')
    st.stop()

# Read + preprocess (same steps as training, see src/inference.py)
try:
    gray, info = read_upload(file_bytes, filename)
except Exception as e:  # corrupt file, unsupported DICOM compression, etc.
    st.error(f'Could not read `{filename}`: {e}')
    st.stop()

tensor, display = prepare_tensor(gray)
explain_class = None if explain_choice == 'Predicted class' else CLASS_NAMES.index(explain_choice)
result = predict_image(model, tensor, device, explain_class=explain_class)

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

col_img, col_cam, col_pred = st.columns([1, 1, 1])

with col_img:
    st.subheader('X-ray')
    st.image(display, clamp=True, width='stretch')
    st.caption(f"{info['format']} · original size {info['original_size'][1]}×{info['original_size'][0]}"
               f" · resized to 224×224")

with col_cam:
    st.subheader('Grad-CAM')
    st.image(overlay(display / 255.0, result['cam'], alpha=alpha), clamp=True, width='stretch')
    st.caption(f"Regions that pushed the model toward **{result['explained_class']}** (red = strongest).")

with col_pred:
    st.subheader('Prediction')
    st.metric('Predicted class', result['pred_name'],
              f"{result['probs'][result['pred_name']]:.0%} confidence", delta_color='off')
    st.write(CLASS_HELP[result['pred_name']])

    fig, ax = plt.subplots(figsize=(4, 2))
    names = list(result['probs'].keys())
    values = list(result['probs'].values())
    colours = ['tab:orange' if n == result['pred_name'] else 'tab:gray' for n in names]
    ax.barh(names, values, color=colours)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    for y, v in enumerate(values):
        ax.text(min(v + 0.02, 0.85), y, f'{v:.2f}', va='center', fontsize=9)
    ax.set_xlabel('Probability')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# Warnings learned from Phases 4 and 5
if result['peak_on_border']:
    st.warning('The heatmap\'s hottest point is near the image edge, outside the lungs (often a text '
               'marker such as "PORTABLE"). In validation this mostly happened when the model did NOT find '
               'an opacity, so treat this explanation with caution.')
if info['view'] not in ('PA', 'AP', 'unknown'):
    st.warning(f"DICOM view position is `{info['view']}`. The model was trained on frontal (PA/AP) X-rays only.")
if result['pred_name'] != 'Normal':
    st.info('Known limitation: the two abnormal classes are often confused with each other. '
            'Both mean "abnormal"; the model rarely calls pneumonia Normal (3.4% on the test set).')

with st.expander('How to read this'):
    st.markdown(
        '- **Prediction:** softmax probabilities over 3 classes. Confidence is the model\'s own score, '
        'not a calibrated clinical probability.\n'
        '- **Grad-CAM:** the 1024 feature maps from DenseNet121\'s last block (7×7 grid) are weighted by how '
        'much each one raises the chosen class score, then summed and upsampled. Each grid cell covers about '
        '1/7 of the image, so the heatmap shows a rough region, not an outline.\n'
        '- **Heatmap scale:** each heatmap is scaled to its own maximum, so a weak signal still shows red. '
        'Compare the heatmap with the probability, not on its own.\n'
        '- **Inputs:** frontal chest X-rays. Other images (lateral views, other body parts, photos) '
        'will still get a prediction, but it means nothing.')
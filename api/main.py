"""FastAPI service: upload a chest X-ray -> prediction + Grad-CAM as JSON.

Run from the repo root:
    python -m uvicorn api.main:app --reload
Then open http://localhost:8000/docs

This file is only the web layer. All model logic is imported from src/, the same
functions the Streamlit app uses, so both always give the same prediction.
"""
import base64
import logging
import time
from contextlib import asynccontextmanager
from io import BytesIO

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image

from api.schemas import ErrorResponse, HealthResponse, PredictionResponse
from api.settings import Settings
from api.uploads import read_xray
from src.gradcam import overlay
from src.inference import ensure_model, load_inference_model, predict_image, prepare_tensor

settings = Settings()

logging.basicConfig(level=settings.log_level.upper(), format='%(asctime)s %(levelname)s %(name)s: %(message)s')
logger = logging.getLogger('api')


# ---------------------------------------------------------------------------
# Startup: load the model once
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app):
    """Code before `yield` runs once at startup; code after it runs at shutdown.

    Loading here (not inside /predict) means no request pays the loading cost.
    If the model can't be loaded, the service refuses to start instead of
    starting up and failing on every request.
    """
    start = time.perf_counter()
    ensure_model(settings.model_path, settings.model_url, settings.model_sha256)
    app.state.device = settings.torch_device()
    app.state.model = load_inference_model(settings.model_path, app.state.device)
    logger.info('model loaded device=%s seconds=%.1f', app.state.device, time.perf_counter() - start)
    yield


app = FastAPI(
    title='Pneumonia Detection API',
    version='1.0.0',
    description='Classifies a frontal chest X-ray as Normal, No Opacity / Not Normal or Lung Opacity, '
                'with a Grad-CAM heatmap.\n\n'
                '**Student portfolio project, not a medical device.** '
                'Do not use it for diagnosis or treatment decisions.',
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Middleware: code that wraps every request
# ---------------------------------------------------------------------------

def too_large_message():
    return f'File is too large. The limit is {settings.max_upload_mb} MB.'


@app.middleware('http')
async def limit_and_log(request: Request, call_next):
    """Reject oversized uploads early, log every request, and turn crashes into a JSON 500."""
    start = time.perf_counter()
    length = request.headers.get('content-length', '')
    # The request is slightly bigger than the file inside it, so allow 1 MB extra here.
    # /predict checks the exact file size afterwards.
    if length.isdigit() and int(length) > settings.max_upload_bytes + 1024 * 1024:
        response = JSONResponse({'detail': too_large_message()}, status_code=413)
    else:
        try:
            response = await call_next(request)
        except Exception:
            logger.exception('unhandled error')
            response = JSONResponse({'detail': 'Internal server error.'}, status_code=500)
    logger.info('%s %s status=%d ms=%.0f', request.method, request.url.path,
                response.status_code, (time.perf_counter() - start) * 1000)
    return response


# Added last, so it is the OUTERMOST layer. Error responses made above then get CORS
# headers too; without them a browser hides the real error from the React app.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_methods=['GET', 'POST'],
    allow_headers=['*'],
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

def to_png_base64(image):
    """uint8 image array -> PNG -> base64 text, because JSON can't carry raw bytes."""
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode('ascii')


@app.get('/health', response_model=HealthResponse)
def health(request: Request):
    """Is the service up? Docker and the hosting platform call this repeatedly."""
    return HealthResponse(
        status='ok',
        model_loaded=request.app.state.model is not None,
        model_sha256=settings.model_sha256,
        device=str(request.app.state.device),
    )


# `def`, not `async def`, on purpose. The model keeps the CPU busy, and inside
# `async def` that would freeze the whole server (even /health) until it finished.
# FastAPI runs plain `def` endpoints in a separate thread instead.
@app.post('/predict', response_model=PredictionResponse,
          responses={400: {'model': ErrorResponse, 'description': 'Empty file'},
                     413: {'model': ErrorResponse, 'description': 'File too large'},
                     415: {'model': ErrorResponse, 'description': 'Not a DICOM, PNG or JPG'}})
def predict(request: Request, file: UploadFile = File(description='Chest X-ray: DICOM, PNG or JPG')):
    """Classify one chest X-ray and explain the prediction with Grad-CAM.

    Returns 422 if the file is the right type but can't be used (damaged, blank,
    several frames, 16-bit PNG).
    """
    if file.size > settings.max_upload_bytes:
        raise HTTPException(413, too_large_message())

    gray, file_type = read_xray(file.file.read(), settings.max_megapixels)

    start = time.perf_counter()
    tensor, display = prepare_tensor(gray)
    result = predict_image(request.app.state.model, tensor, request.app.state.device)
    heatmap = overlay(display / 255.0, result['cam'])

    # The filename is never logged: hospital filenames can contain patient names.
    logger.info('prediction type=%s pred=%s peak_on_border=%s inference_ms=%.0f', file_type,
                result['pred_name'], result['peak_on_border'], (time.perf_counter() - start) * 1000)

    return PredictionResponse(
        pred_name=result['pred_name'],
        confidence=result['probs'][result['pred_name']],
        probs=result['probs'],
        peak_on_border=result['peak_on_border'],
        xray_png_base64=to_png_base64(display),
        gradcam_png_base64=to_png_base64((heatmap * 255).round().astype(np.uint8)),
    )

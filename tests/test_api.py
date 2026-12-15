"""Tests for the FastAPI service.

Run from the repo root:
    python -m pytest tests -v

They use the real checkpoint (downloaded on first run if it isn't in models/) and
synthetic images, so no patient data is needed. The images aren't X-rays: these
tests check that the SERVICE works, not how accurate the model is (Phase 4 did that).
"""
import base64
from io import BytesIO

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.encaps import encapsulate
from pydicom.uid import ExplicitVRLittleEndian, JPEGLosslessSV1, generate_uid

import api.main as main
from src.gradcam import CLASS_NAMES
from src.inference import predict_image, prepare_tensor, read_upload


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def client():
    """`with` runs the app's startup code, so the model is loaded once for all tests."""
    with TestClient(main.app) as c:
        yield c


def smooth_image():
    """A 512x512 uint8 pattern with no sharp edges."""
    y, x = np.mgrid[0:512, 0:512]
    return ((np.sin(x / 60) * np.cos(y / 80) + 1) * 127).astype(np.uint8)


def image_bytes(array, fmt='PNG'):
    buffer = BytesIO()
    Image.fromarray(array).save(buffer, format=fmt)
    return buffer.getvalue()


def dicom_bytes(array, photometric='MONOCHROME2', frames=None, syntax=ExplicitVRLittleEndian):
    """A minimal valid DICOM file holding `array`."""
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = syntax
    meta.MediaStorageSOPClassUID = '1.2.840.10008.5.1.4.1.1.7'
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset('test', {}, file_meta=meta, preamble=b'\0' * 128)
    ds.Rows, ds.Columns = array.shape[-2:]
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated = ds.BitsStored = array.dtype.itemsize * 8
    ds.HighBit = ds.BitsStored - 1
    ds.PixelRepresentation = 0
    if frames:
        ds.NumberOfFrames = frames
    if syntax.is_compressed:
        ds.PixelData = encapsulate([b'\xff\xd8not a real jpeg\xff\xd9'])
        ds['PixelData'].VR = 'OB'
    else:
        ds.PixelData = array.tobytes()
    buffer = BytesIO()
    ds.save_as(buffer, enforce_file_format=True)
    return buffer.getvalue()


def post(client, data, filename='xray.png'):
    return client.post('/predict', files={'file': (filename, data)})


# ---------------------------------------------------------------------------
# Working requests
# ---------------------------------------------------------------------------

def test_health(client):
    r = client.get('/health')
    assert r.status_code == 200
    assert r.json()['status'] == 'ok'
    assert r.json()['model_loaded'] is True


@pytest.mark.parametrize('data, filename', [
    (image_bytes(smooth_image()), 'xray.png'),
    (image_bytes(smooth_image(), 'JPEG'), 'xray.jpg'),
    (dicom_bytes(smooth_image()), 'xray.dcm'),
    (dicom_bytes(smooth_image().astype(np.uint16) * 16), 'xray16.dcm'),
    (dicom_bytes(smooth_image()), 'IM0001'),        # hospital DICOM without an extension
    (image_bytes(smooth_image()), 'wrong.dcm'),     # PNG with the wrong extension
], ids=['png', 'jpg', 'dicom', 'dicom-16bit', 'dicom-no-extension', 'png-named-dcm'])
def test_valid_upload(client, data, filename):
    r = post(client, data, filename)
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body['probs']) == set(CLASS_NAMES)
    assert sum(body['probs'].values()) == pytest.approx(1, abs=1e-5)
    assert body['pred_name'] == max(body['probs'], key=body['probs'].get)
    assert body['confidence'] == body['probs'][body['pred_name']]
    assert isinstance(body['peak_on_border'], bool)
    for key, mode in [('xray_png_base64', 'L'), ('gradcam_png_base64', 'RGB')]:
        img = Image.open(BytesIO(base64.b64decode(body[key])))
        assert (img.format, img.size, img.mode) == ('PNG', (224, 224), mode)


def test_api_matches_src(client):
    """Parity: the API must give the same answer as calling src/ directly (what Streamlit does)."""
    data = image_bytes(smooth_image())
    body = post(client, data).json()
    gray, _ = read_upload(data, 'xray.png')
    tensor, _ = prepare_tensor(gray)
    expected = predict_image(main.app.state.model, tensor, main.app.state.device)
    assert body['pred_name'] == expected['pred_name']
    assert body['peak_on_border'] == expected['peak_on_border']
    assert body['probs'] == pytest.approx(expected['probs'], abs=1e-6)


def test_monochrome1_is_inverted(client):
    """An inverted DICOM marked MONOCHROME1 is the same picture, so the same prediction."""
    normal = post(client, dicom_bytes(smooth_image())).json()
    inverted = post(client, dicom_bytes(255 - smooth_image(), photometric='MONOCHROME1')).json()
    assert inverted['probs'] == pytest.approx(normal['probs'], abs=1e-6)


def test_16bit_png_matches_16bit_dicom(client):
    """Regression test: 16-bit PNGs used to be clipped to almost pure white."""
    pixels = smooth_image().astype(np.uint16) * 16
    png = post(client, image_bytes(pixels), 'xray16.png').json()
    dicom = post(client, dicom_bytes(pixels), 'xray16.dcm').json()
    assert png['probs'] == pytest.approx(dicom['probs'], abs=1e-6)
    assert png['xray_png_base64'] == dicom['xray_png_base64']


# ---------------------------------------------------------------------------
# Bad requests: each must give a clear 4xx, never a 500
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('data, filename, status, message', [
    (b'', 'empty.png', 400, 'empty'),
    (b'just some text', 'notes.txt', 415, 'Unsupported'),
    (b'just some text', 'fake.png', 415, 'Unsupported'),
    (image_bytes(smooth_image())[:500], 'cut.png', 422, 'damaged'),
    (image_bytes(np.zeros((300, 300), np.uint8)), 'black.png', 422, 'blank'),
    (dicom_bytes(np.stack([smooth_image()] * 3), frames=3), 'video.dcm', 422, 'frames'),
    (dicom_bytes(smooth_image(), syntax=JPEGLosslessSV1), 'lossless.dcm', 422, 'compression'),
], ids=['empty', 'text', 'text-named-png', 'truncated', 'blank', 'multi-frame', 'bad-compression'])
def test_bad_upload(client, data, filename, status, message):
    r = post(client, data, filename)
    assert r.status_code == status, r.text
    assert message in r.json()['detail']


def test_missing_file(client):
    assert client.post('/predict').status_code == 422


@pytest.mark.parametrize('size_mb', [1.5, 5], ids=['caught-in-endpoint', 'caught-in-middleware'])
def test_file_too_large(client, monkeypatch, size_mb):
    monkeypatch.setattr(main.settings, 'max_upload_mb', 1)
    r = post(client, b'\0' * int(size_mb * 1024 * 1024))
    assert r.status_code == 413
    assert '1 MB' in r.json()['detail']


def test_too_many_pixels(client, monkeypatch):
    monkeypatch.setattr(main.settings, 'max_megapixels', 0)
    for data in (image_bytes(smooth_image()), dicom_bytes(smooth_image())):
        r = post(client, data)
        assert r.status_code == 422
        assert 'megapixels' in r.json()['detail']


# ---------------------------------------------------------------------------
# CORS and crashes
# ---------------------------------------------------------------------------

def test_cors(client):
    allowed = client.get('/health', headers={'Origin': main.settings.cors_origin_list[0]})
    assert allowed.headers['access-control-allow-origin'] == main.settings.cors_origin_list[0]
    blocked = client.get('/health', headers={'Origin': 'https://evil.example'})
    assert 'access-control-allow-origin' not in blocked.headers


def test_crash_returns_json_500(client, monkeypatch):
    """A bug in our code gives a generic JSON 500 (no internals leaked) that the React app can read."""
    def boom(*args, **kwargs):
        raise RuntimeError('secret detail')
    monkeypatch.setattr(main, 'predict_image', boom)
    r = client.post('/predict', files={'file': ('x.png', image_bytes(smooth_image()))},
                    headers={'Origin': main.settings.cors_origin_list[0]})
    assert r.status_code == 500
    assert r.json() == {'detail': 'Internal server error.'}
    assert 'access-control-allow-origin' in r.headers

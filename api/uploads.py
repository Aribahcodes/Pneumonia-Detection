"""Checks on an uploaded file before it reaches the model.

Reading and converting the image is still done by src.inference.read_upload.
This file only decides whether the upload is something that function can handle
correctly, and turns every failure into a clear HTTP error.

Status codes used:
    400  the file is empty
    413  the file is too big
    415  not a DICOM, PNG or JPG
    422  the right type of file, but unreadable or unsuitable
"""
import logging
from io import BytesIO

import pydicom
from fastapi import HTTPException
from PIL import Image

from src.inference import read_upload

logger = logging.getLogger('api')


def detect_type(data):
    """Work out the file type from its first bytes. Returns 'dcm', 'png', 'jpg' or None.

    The filename is not trusted: anyone can rename a file, and DICOMs exported
    from hospital systems often have no extension at all (e.g. 'IM0001').
    """
    if data[128:132] == b'DICM':
        return 'dcm'
    if data.startswith(b'\x89PNG\r\n\x1a\n'):
        return 'png'
    if data.startswith(b'\xff\xd8\xff'):
        return 'jpg'
    return None


def _check_pixel_count(width, height, max_megapixels):
    if width * height > max_megapixels * 1_000_000:
        raise HTTPException(422, f'Image is {width}x{height} pixels; the limit is {max_megapixels} megapixels.')


def _check_dicom_header(data, max_megapixels):
    """Checks that only need the DICOM header, so no pixels are decoded yet."""
    ds = pydicom.dcmread(BytesIO(data), stop_before_pixels=True)
    if 'Rows' not in ds or 'Columns' not in ds:
        raise HTTPException(422, 'This DICOM file contains no image.')
    if int(ds.get('NumberOfFrames') or 1) > 1:
        raise HTTPException(422, 'This DICOM has several frames. Send a single chest X-ray image.')
    _check_pixel_count(ds.Columns, ds.Rows, max_megapixels)


def _check_image_header(data, max_megapixels):
    """Checks for PNG/JPG. Image.open reads only the header at this point."""
    img = Image.open(BytesIO(data))
    _check_pixel_count(*img.size, max_megapixels)
    if img.mode.startswith(('I', 'F')):
        # read_upload uses Pillow's convert('L'), which clips 16-bit values at 255.
        # Almost every pixel turns white and the prediction would be meaningless.
        raise HTTPException(422, '16-bit PNGs are not supported. Send the original DICOM or an 8-bit PNG.')


def read_xray(data, max_megapixels):
    """Uploaded bytes -> (grayscale uint8 image, file type). Raises HTTPException if unusable."""
    if not data:
        raise HTTPException(400, 'The uploaded file is empty.')

    file_type = detect_type(data)
    if file_type is None:
        raise HTTPException(415, 'Unsupported file type. Send a DICOM, PNG or JPG.')

    try:
        if file_type == 'dcm':
            _check_dicom_header(data, max_megapixels)
        else:
            _check_image_header(data, max_megapixels)
        # read_upload picks its reader from the file extension, so give it the type we detected
        gray, _ = read_upload(data, f'upload.{file_type}')
    except HTTPException:
        raise
    except Exception as e:
        # Decoders raise many different exception types on bad files. Log only the type:
        # the message could quote patient details from the DICOM header.
        logger.warning('decode failed type=%s error=%s', file_type, type(e).__name__)
        hint = ' or use a DICOM compression this service cannot decode' if file_type == 'dcm' else ''
        raise HTTPException(422, f'Could not read this file. It may be damaged{hint}.') from e

    if gray.min() == gray.max():
        raise HTTPException(422, 'The image is blank (every pixel has the same value).')
    return gray, file_type

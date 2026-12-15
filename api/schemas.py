"""The shape of the JSON the API returns.

FastAPI uses these classes to check every response before it is sent and to
generate the interactive docs at /docs. They are the contract the React app
(or a hospital's own software) codes against.
"""
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(examples=['ok'])
    model_loaded: bool
    model_sha256: str = Field(description='Which exact checkpoint is serving predictions')
    device: str = Field(examples=['cpu'])


class PredictionResponse(BaseModel):
    pred_name: str = Field(description='Predicted class', examples=['Lung Opacity'])
    confidence: float = Field(
        ge=0, le=1,
        description='Softmax probability of the predicted class. Not a calibrated chance of disease.')
    probs: dict[str, float] = Field(description='Probability of each class; they sum to 1')
    peak_on_border: bool = Field(
        description='True if the hottest Grad-CAM point is in the outer 15% of the image, '
                    'so the model may be reacting to a text marker or image edge, not the lungs')
    xray_png_base64: str = Field(description='The 224x224 X-ray the model saw, as a base64 PNG')
    gradcam_png_base64: str = Field(description='Grad-CAM heatmap over that X-ray, as a base64 PNG')


class ErrorResponse(BaseModel):
    detail: str = Field(description='What was wrong with the request, in plain words')

"""Service configuration, read from environment variables.

Why environment variables: the same code has to run on a laptop, in Docker and
on a cloud host. Only the settings change between them, never the code.

Every field below can be overridden by the environment variable of the same name
in capitals, e.g. MAX_UPLOAD_MB=10. A value of the wrong type (MAX_UPLOAD_MB=abc)
stops the service at startup with a clear error.
"""
from pathlib import Path

import torch
from pydantic_settings import BaseSettings

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # Model: same checkpoint, URL and hash as the Streamlit app.
    # If you change MODEL_URL to a new checkpoint, change MODEL_SHA256 with it.
    model_path: Path = ROOT / 'models' / 'model_finetune.pt'
    model_url: str = ('https://github.com/Aribahcodes/Pneumonia-Detection/'
                      'releases/download/v1.0/model_finetune.pt')
    model_sha256: str = '0beb0b2b214faf89fd0204f908cf28b8bae1369ad9270d40468c3a7fb1740e83'
    device: str = 'auto'               # 'auto', 'cpu' or 'cuda'

    # Upload limits
    max_upload_mb: int = 20            # a 12-bit or 16-bit chest DICOM is often 10-18 MB
    max_megapixels: int = 50           # stops a tiny file that unpacks into a huge image

    # Websites allowed to call this API from a browser, comma-separated.
    # The default is the address of Vite's dev server (the React app, Phase 9).
    cors_origins: str = 'http://localhost:5173'

    log_level: str = 'INFO'

    @property
    def max_upload_bytes(self):
        return self.max_upload_mb * 1024 * 1024

    @property
    def cors_origin_list(self):
        return [o.strip().rstrip('/') for o in self.cors_origins.split(',') if o.strip()]

    def torch_device(self):
        if self.device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return torch.device(self.device)

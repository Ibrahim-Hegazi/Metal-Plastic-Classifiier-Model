"""Settings for stage 09 (inference: local web demo).

Named app_config (not config) on purpose: stage 08's `config.py` is imported by the shared model loader
and the two must not shadow each other.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INFERENCE_DIR = Path(__file__).resolve().parent
STATIC_DIR = INFERENCE_DIR / "static"
EVALUATION_DIR = PROJECT_ROOT / "08 Model Evaluation"        # holds the model loader we reuse (predictors.py)
MODELS_DIR = PROJECT_ROOT / "10 Outputs" / "models"

# Local only: the server is not reachable from other computers. Change HOST deliberately if that is ever wanted.
HOST = "127.0.0.1"
PORT = 8000

# Names shown in the web page (keys are the folder names produced by stage 07)
MODEL_DISPLAY_NAMES = {
    "yolo11n-cls": "YOLO11n-cls",
    "resnet18": "ResNet18",
    "efficientnet_b0": "EfficientNet-B0",
}

MAX_UPLOAD_MB = 10
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}

# The final answer is flagged "uncertain" if the models do not all agree or if their average
# confidence in the winning label is below this value.
UNCERTAIN_BELOW = 0.70

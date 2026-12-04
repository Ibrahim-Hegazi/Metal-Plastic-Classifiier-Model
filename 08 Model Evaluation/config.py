"""Settings for stage 08 (model evaluation)."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "01 Data" / "processed"
MODELS_DIR = PROJECT_ROOT / "10 Outputs" / "models"
REPORTS_DIR = PROJECT_ROOT / "10 Outputs" / "reports"
ULTRALYTICS_DIR = PROJECT_ROOT / "10 Outputs" / "_ultralytics_scratch"   # keeps Ultralytics' settings inside the project

CLASSES = ("metal", "plastic")      # order of the probability columns everywhere in this stage
MODEL_NAMES = ("yolo11n-cls", "resnet18", "efficientnet_b0")
IMAGE_SIZE = 224                    # must match training (stage 07)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

BATCH_SIZE = 32
LATENCY_IMAGES_GPU = 100            # images timed one-by-one (batch size 1) after a short warm-up
LATENCY_IMAGES_CPU = 30
WARMUP_IMAGES = 5
GALLERY_MAX_IMAGES = 24             # misclassified-image gallery size
GALLERY_MIN_MODELS_WRONG = 2        # an image enters the gallery if at least this many models miss it

EVAL_VERSION = 1                    # bump when metric/measurement code changes, to invalidate cached results

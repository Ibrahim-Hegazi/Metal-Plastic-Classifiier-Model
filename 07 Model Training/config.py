"""Settings for stage 07 (model training). One place for every hyper-parameter, so all three
models are trained under the same conditions."""
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "01 Data" / "processed"
WEIGHTS_DIR = PROJECT_ROOT / "02 Environment Setup" / "pretrained_weights"
OUTPUT_DIR = PROJECT_ROOT / "10 Outputs"
MODELS_DIR = OUTPUT_DIR / "models"
SMOKE_MODELS_DIR = OUTPUT_DIR / "_smoke" / "models"      # --smoke runs never touch the real results
# Ultralytics' own settings file, runs and demo datasets live here instead of the user's AppData / the
# current folder, so the pipeline never changes the user's own Ultralytics configuration.
ULTRALYTICS_DIR = OUTPUT_DIR / "_ultralytics_scratch"

# ----------------------------------------------------------------- shared hyper-parameters
SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 32          # fits the 4 GB GPU with mixed precision
EPOCHS = 30
PATIENCE = 8             # stop if validation accuracy has not improved for this many epochs
LEARNING_RATE = 3e-4     # AdamW + cosine decay, full fine-tuning
WORKERS = 4              # data-loading processes

# ----------------------------------------------------------------- regularisation (against overfitting)
# Recipe v1 reached ~100% train accuracy and train loss ~0 while val/test stayed at 94-99%: the nets
# were memorising the 1143 training photos (and their fixed offline-augmented copies). v2 makes
# memorising harder without changing the data or the models:
WEIGHT_DECAY = 0.05      # v1: 1e-4. AdamW's decoupled decay; 0.01-0.1 is the usual range
HEAD_DROPOUT = 0.3       # dropout before the final classification layer (all three models)
LABEL_SMOOTHING = 0.1    # torchvision models only: Ultralytics 8.4 has no such option
ONLINE_AUGMENTATION = True   # torchvision models: fresh random crop/flip/colour jitter every epoch
# Ultralytics: keep its own online augmentation but drop the unrealistic parts (the RandAugment
# policy inverts/posterises colours, and erasing blanks out boxes; colour matters for metal vs plastic).
YOLO_AUGMENT = dict(auto_augment=None, erasing=0.0, hsv_h=0.01, hsv_s=0.3, hsv_v=0.3, scale=0.4)
# bump when any of the code-level choices above change, so finished models are retrained
RECIPE_VERSION = "v2: online-aug + wd0.05 + dropout0.3 + label-smoothing0.1 + select-by-val-loss + milder-yolo-aug"

# ImageNet statistics, used by the torchvision models (YOLO handles its own preprocessing)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class ModelSpec:
    name: str                 # matches the name in pretrained_weights/manifest.json
    framework: str            # "ultralytics" or "torchvision"
    builder: str = ""         # torchvision.models function name


MODELS = (
    ModelSpec("yolo11n-cls", "ultralytics"),
    ModelSpec("resnet18", "torchvision", "resnet18"),
    ModelSpec("efficientnet_b0", "torchvision", "efficientnet_b0"),
)

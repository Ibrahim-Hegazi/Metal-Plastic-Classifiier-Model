"""Settings for stage 03 (data extraction)."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "01 Data"
RAW_DIR = DATA_DIR / "raw"

# Only these classes are extracted; every other class in the zips is ignored.
CLASSES = ("metal", "plastic")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# source name -> zip file inside "01 Data"
SOURCES = {
    "trashnet": "hugging-face-dataset.zip",
    "kaggle": "kaggle-dataset.zip",
}

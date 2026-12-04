"""Settings for stage 04 (dataset curation)."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "01 Data"
RAW_DIR = DATA_DIR / "raw"
CURATED_DIR = DATA_DIR / "curated"

CLASSES = ("metal", "plastic")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Which copy to keep when the same picture exists in several sources (earlier = preferred
# when image resolution is equal).
SOURCE_PRIORITY = ("kaggle", "trashnet")

MIN_SIDE_PX = 32            # smaller images are treated as broken

# Near-duplicate detection: perceptual hash of HASH_SIZE x HASH_SIZE bits (HASH_SIZE**2 bits in
# total). Two images whose hashes differ in at most NEAR_DUPLICATE_MAX_BITS bits are "the same
# picture". 16x16 bits keeps different objects on similar white backgrounds apart.
HASH_SIZE = 16
NEAR_DUPLICATE_MAX_BITS = 10

JPEG_QUALITY = 95           # only used if an input must be converted to RGB JPEG

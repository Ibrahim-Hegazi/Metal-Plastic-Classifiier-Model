"""Settings for stage 06 (data augmentation)."""
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "01 Data"
PROCESSED_DIR = DATA_DIR / "processed"
TRAIN_DIR = PROCESSED_DIR / "train"          # the ONLY folder this stage writes to

CLASSES = ("metal", "plastic")
SEED = 42

COPIES_PER_IMAGE = 2          # every training image gets this many augmented copies
BALANCE_CLASSES = True        # then top up the smaller class with extra copies until counts match
JPEG_QUALITY = 95

AUGMENTED_NAME = re.compile(r"__aug\d+\.jpg$")

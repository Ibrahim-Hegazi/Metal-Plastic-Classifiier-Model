"""Settings for stage 05 (data splitting)."""
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "01 Data"
CURATED_DIR = DATA_DIR / "curated"
PROCESSED_DIR = DATA_DIR / "processed"

CLASSES = ("metal", "plastic")
SPLITS = ("train", "val", "test")
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}   # must sum to 1
SEED = 42

# Files written by stage 06 into processed/train; stage 05 must leave them alone.
AUGMENTED_NAME = re.compile(r"__aug\d+\.jpg$")

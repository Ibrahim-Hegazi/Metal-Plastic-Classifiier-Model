"""Stage 06 - augment the TRAINING split only.

    <venv python> "06 Data Augmentation/augment_data.py"

Reads 01 Data/processed/train, writes <name>__aug<N>.jpg copies next to the originals, plus
augmentation.csv. Validation and test images are never read or written.

Idempotent and deterministic: the list of augmented files is a pure function of the training
originals and config.py, and each file's randomness is seeded from its own name. Existing correct
files are skipped, stale ones (from an older plan) are deleted.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import sys

import torch
from PIL import Image
from torchvision.transforms import v2
from tqdm import tqdm

import config

STATE_FILE = "augmentation_state.json"


# --------------------------------------------------------------------------- plan
def read_train_files() -> dict[str, list[str]]:
    splits_csv = config.PROCESSED_DIR / "splits.csv"
    if not splits_csv.exists():
        sys.exit(f"[augment] {splits_csv} not found. Run stage 05 (Data Splitting) first.")
    files: dict[str, list[str]] = {label: [] for label in config.CLASSES}
    with splits_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == "train":
                files[row["label"]].append(row["filename"])
    return {label: sorted(names) for label, names in files.items()}


def build_plan(train_files: dict[str, list[str]]) -> dict[str, dict]:
    """{augmented file name: {source, label, index}} - which copies should exist."""
    plan: dict[str, dict] = {}
    full = {label: len(names) * (1 + config.COPIES_PER_IMAGE) for label, names in train_files.items()}
    target = max(full.values()) if config.BALANCE_CLASSES else None

    for label, names in train_files.items():
        for name in names:
            for k in range(1, config.COPIES_PER_IMAGE + 1):
                plan[aug_name(name, k)] = {"source": name, "label": label, "index": k}
        if target is not None and names:
            order = list(names)
            random.Random(f"{config.SEED}:{label}:extra").shuffle(order)
            for i in range(target - full[label]):                      # spread extras evenly over the class
                name, k = order[i % len(order)], config.COPIES_PER_IMAGE + 1 + i // len(order)
                plan[aug_name(name, k)] = {"source": name, "label": label, "index": k}
    return plan


def aug_name(source_name: str, k: int) -> str:
    return f"{source_name[:-len('.jpg')]}__aug{k}.jpg"


def signature(train_files: dict[str, list[str]]) -> str:
    settings = (config.SEED, config.COPIES_PER_IMAGE, config.BALANCE_CLASSES, config.JPEG_QUALITY, AUG_RECIPE)
    payload = repr(settings) + json.dumps(train_files, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


# --------------------------------------------------------------------------- augmentation
AUG_RECIPE = "rrc0.65-1|hflip.5|vflip.1|jitter.25/.25/.2/.02|blur.2"   # bump when build_transform changes


def build_transform(width: int, height: int) -> v2.Compose:
    aspect = width / height
    return v2.Compose([
        # zoom/crop in, keeping the original aspect ratio and output size
        v2.RandomResizedCrop(size=(height, width), scale=(0.65, 1.0), ratio=(aspect * 0.9, aspect * 1.1), antialias=True),
        v2.RandomHorizontalFlip(0.5),
        v2.RandomVerticalFlip(0.1),
        # lighting/camera variation; hue stays tiny because colour helps tell metal from plastic
        v2.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.02),
        v2.RandomApply([v2.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2),
    ])


def make_augmented(source_path, target_path, name: str) -> None:
    seed = int(hashlib.sha256(f"{config.SEED}:{name}".encode()).hexdigest()[:8], 16)
    torch.manual_seed(seed)                                            # per-file seed -> reproducible output
    with Image.open(source_path) as img:
        img = img.convert("RGB")
        out = build_transform(*img.size)(img)
    partial = target_path.with_name(target_path.name + ".part")
    out.save(partial, "JPEG", quality=config.JPEG_QUALITY)
    os.replace(partial, target_path)


# --------------------------------------------------------------------------- run
def existing_augmented() -> set[tuple[str, str]]:
    found = set()
    for label in config.CLASSES:
        folder = config.TRAIN_DIR / label
        if folder.is_dir():
            found |= {(label, p.name) for p in folder.iterdir() if p.is_file() and (config.AUGMENTED_NAME.search(p.name) or p.suffix == ".part")}
    return found


def main() -> None:
    train_files = read_train_files()
    plan = build_plan(train_files)
    sig = signature(train_files)

    # remove anything augmented that the current plan does not want (old plan, interrupted run)
    wanted = {(info["label"], name) for name, info in plan.items()}
    stale = existing_augmented() - wanted
    for label, name in stale:
        (config.TRAIN_DIR / label / name).unlink()

    todo = [(name, info) for name, info in sorted(plan.items())
            if not (config.TRAIN_DIR / info["label"] / name).is_file()]
    for name, info in tqdm(todo, desc="Augmenting train images", unit="img", disable=not todo):
        make_augmented(config.TRAIN_DIR / info["label"] / info["source"],
                       config.TRAIN_DIR / info["label"] / name, name)

    rows = [{"filename": name, "source_filename": info["source"], "label": info["label"], "aug_index": info["index"]}
            for name, info in sorted(plan.items())]
    with (config.PROCESSED_DIR / "augmentation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["filename", "source_filename", "label", "aug_index"])
        writer.writeheader()
        writer.writerows(rows)
    (config.PROCESSED_DIR / STATE_FILE).write_text(json.dumps({"signature": sig}, indent=2), encoding="utf-8")

    print(f"[augment] created: {len(todo)}, already there: {len(plan) - len(todo)}, removed stale: {len(stale)}")
    for label in config.CLASSES:
        originals = len(train_files[label])
        augmented = sum(1 for info in plan.values() if info["label"] == label)
        print(f"[augment] train/{label:<8} originals: {originals:>4}  augmented: {augmented:>4}  total: {originals + augmented:>4}")


if __name__ == "__main__":
    main()

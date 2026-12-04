"""Stage 04 - build the clean metal/plastic mini dataset from 01 Data/raw.

    <venv python> "04 Dataset Curation/curate_dataset.py"

Steps: validate images -> detect exact + near duplicates (perceptual hash) -> drop images that
carry both labels -> write 01 Data/curated/{metal,plastic}/ with manifest.csv and removed.csv.

Idempotent: the output is a pure function of the raw files and config.py. It is built in
"curated.tmp" and swapped in only when complete; if nothing changed it is left untouched.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image
from tqdm import tqdm

import config

STATE_FILE = "curation_state.json"


@dataclass
class Item:
    source: str
    label: str
    path: Path
    sha256: str = ""
    phash: str = ""
    width: int = 0
    height: int = 0
    needs_resave: bool = False          # not an RGB JPEG: re-encode instead of copying bytes
    bits: np.ndarray = field(default=None, repr=False)

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def sort_key(self) -> tuple:
        """Preference when several copies of one picture exist: biggest, then preferred source."""
        priority = config.SOURCE_PRIORITY.index(self.source) if self.source in config.SOURCE_PRIORITY else 99
        return (-(self.width * self.height), priority, self.sha256)


# --------------------------------------------------------------------------- scanning / state
def scan_raw() -> list[Item]:
    items = []
    for source in sorted(p.name for p in config.RAW_DIR.iterdir() if p.is_dir()) if config.RAW_DIR.is_dir() else []:
        for label in config.CLASSES:
            folder = config.RAW_DIR / source / label
            if folder.is_dir():
                items += [Item(source, label, p) for p in sorted(folder.iterdir())
                          if p.is_file() and p.suffix.lower() in config.IMAGE_EXTENSIONS]
    return items


def input_signature(items: list[Item]) -> str:
    """Fingerprint of the raw files (name + size) and every setting that affects the result."""
    digest = hashlib.sha256()
    settings = (config.HASH_SIZE, config.NEAR_DUPLICATE_MAX_BITS, config.MIN_SIDE_PX,
                config.SOURCE_PRIORITY, config.JPEG_QUALITY)
    digest.update(repr(settings).encode())
    for item in items:
        digest.update(f"{item.source}/{item.label}/{item.name}:{item.path.stat().st_size}\n".encode())
    return digest.hexdigest()


def is_up_to_date(signature: str) -> bool:
    state_path, manifest = config.CURATED_DIR / STATE_FILE, config.CURATED_DIR / "manifest.csv"
    if not (state_path.exists() and manifest.exists()):
        return False
    try:
        if json.loads(state_path.read_text(encoding="utf-8")).get("signature") != signature:
            return False
        with manifest.open(newline="", encoding="utf-8") as handle:
            return all((config.CURATED_DIR / row["label"] / row["filename"]).exists()
                       for row in csv.DictReader(handle))
    except (OSError, ValueError, KeyError):
        return False


# --------------------------------------------------------------------------- analysis
def analyze(item: Item) -> str | None:
    """Fill in hashes/size. Returns a rejection reason, or None if the image is usable."""
    data = item.path.read_bytes()
    item.sha256 = hashlib.sha256(data).hexdigest()
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()                                  # full decode: catches truncated files
            item.width, item.height = img.size
            item.needs_resave = not (img.format == "JPEG" and img.mode == "RGB")
            rgb = img.convert("RGB")
    except Exception as exc:                            # noqa: BLE001 - any decode problem = unusable
        return f"unreadable ({type(exc).__name__})"
    if min(item.width, item.height) < config.MIN_SIDE_PX:
        return "too_small"
    hash_ = imagehash.phash(rgb, hash_size=config.HASH_SIZE)
    item.phash = str(hash_)
    item.bits = hash_.hash.flatten()
    return None


def hamming_matrix(items: list[Item]) -> np.ndarray:
    signs = np.stack([item.bits for item in items]).astype(np.float32) * 2 - 1
    length = signs.shape[1]
    return np.rint((length - signs @ signs.T) / 2).astype(np.int32)


# --------------------------------------------------------------------------- curation logic
def curate(items: list[Item]) -> tuple[list[Item], list[dict]]:
    removed: list[dict] = []

    def log(item: Item, reason: str, partner: Item | None = None, distance: int | str = "") -> None:
        removed.append({"source": item.source, "label": item.label, "original_name": item.name,
                        "sha256": item.sha256, "reason": reason,
                        "kept_partner": f"{partner.source}/{partner.label}/{partner.name}" if partner else "",
                        "distance_bits": distance})

    usable = []
    for item in tqdm(items, desc="Validating + hashing", unit="img"):
        reason = analyze(item)
        if reason:
            log(item, reason)
        else:
            usable.append(item)
    if not usable:
        return [], removed

    dist = hamming_matrix(usable)
    near = dist <= config.NEAR_DUPLICATE_MAX_BITS
    np.fill_diagonal(near, False)
    labels = np.array([config.CLASSES.index(i.label) for i in usable])

    nearest = np.where(np.eye(len(usable), dtype=bool), 10**6, dist).min(axis=1)
    profile = Counter("0 (identical)" if d == 0 else f"1-{config.NEAR_DUPLICATE_MAX_BITS}" if d <= config.NEAR_DUPLICATE_MAX_BITS
                      else f"{config.NEAR_DUPLICATE_MAX_BITS + 1}-{2 * config.NEAR_DUPLICATE_MAX_BITS}" if d <= 2 * config.NEAR_DUPLICATE_MAX_BITS
                      else "farther" for d in nearest)
    print("[curate] distance (bits) from each image to its closest other image: "
          + ", ".join(f"{k}: {v}" for k, v in sorted(profile.items())))

    # Same picture labelled both ways -> the label cannot be trusted -> drop every such image.
    conflict = (near & (labels[:, None] != labels[None, :])).any(axis=1)
    for i in np.flatnonzero(conflict):
        others = np.flatnonzero(near[i] & (labels != labels[i]))
        j = others[np.argmin(dist[i, others])]
        log(usable[i], "label_conflict", usable[j], int(dist[i, j]))

    # Greedy de-duplication: best copy first; a later image is dropped if it is near a kept one.
    kept_mask = np.zeros(len(usable), dtype=bool)
    order = sorted((i for i in range(len(usable)) if not conflict[i]), key=lambda i: usable[i].sort_key)
    for i in order:
        twins = np.flatnonzero(near[i] & kept_mask)
        if twins.size == 0:
            kept_mask[i] = True
            continue
        j = twins[np.argmin(dist[i, twins])]
        reason = "exact_duplicate" if usable[i].sha256 == usable[j].sha256 else "near_duplicate"
        log(usable[i], reason, usable[j], int(dist[i, j]))

    kept = [usable[i] for i in range(len(usable)) if kept_mask[i]]
    return sorted(kept, key=lambda it: (it.label, it.source, it.name)), removed


# --------------------------------------------------------------------------- output
def write_output(kept: list[Item], removed: list[dict], signature: str) -> None:
    tmp = config.CURATED_DIR.with_name(config.CURATED_DIR.name + ".tmp")
    old = config.CURATED_DIR.with_name(config.CURATED_DIR.name + ".old")
    shutil.rmtree(tmp, ignore_errors=True)
    for label in config.CLASSES:
        (tmp / label).mkdir(parents=True)

    rows, used_names = [], set()
    for item in tqdm(kept, desc="Writing curated images", unit="img"):
        filename = f"{item.label}_{item.sha256[:12]}.jpg"
        if filename in used_names:
            sys.exit(f"[curate] file name collision on {filename}")
        used_names.add(filename)
        target = tmp / item.label / filename
        if item.needs_resave:
            with Image.open(item.path) as img:
                img.convert("RGB").save(target, "JPEG", quality=config.JPEG_QUALITY)
        else:
            shutil.copyfile(item.path, target)
        rows.append({"filename": filename, "label": item.label, "source": item.source,
                     "original_name": item.name, "sha256": item.sha256, "phash": item.phash,
                     "width": item.width, "height": item.height})

    def write_csv(name: str, columns: list[str], data: list[dict]) -> None:
        with (tmp / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(data)

    write_csv("manifest.csv", ["filename", "label", "source", "original_name", "sha256", "phash", "width", "height"], rows)
    write_csv("removed.csv", ["source", "label", "original_name", "sha256", "reason", "kept_partner", "distance_bits"],
              sorted(removed, key=lambda r: (r["reason"], r["source"], r["label"], r["original_name"])))
    (tmp / STATE_FILE).write_text(json.dumps({"signature": signature, "kept": len(rows)}, indent=2), encoding="utf-8")

    shutil.rmtree(old, ignore_errors=True)              # swap in the finished folder
    if config.CURATED_DIR.exists():
        os.replace(config.CURATED_DIR, old)
    os.replace(tmp, config.CURATED_DIR)
    shutil.rmtree(old, ignore_errors=True)


def print_summary(items: list[Item], kept: list[Item], removed: list[dict]) -> None:
    print("\n[curate] raw images found : " + ", ".join(f"{s}/{l}: {n}" for (s, l), n in sorted(Counter((i.source, i.label) for i in items).items())))
    print("[curate] removed          : " + (", ".join(f"{r}: {n}" for r, n in sorted(Counter(x['reason'] for x in removed).items())) or "nothing"))
    counts = Counter(i.label for i in kept)
    print("[curate] KEPT             : " + ", ".join(f"{label}: {counts[label]}" for label in config.CLASSES) + f"  (total {len(kept)})")
    print(f"[curate] output           : {config.CURATED_DIR}")


def main() -> None:
    items = scan_raw()
    if not items:
        sys.exit(f"[curate] No images in {config.RAW_DIR}. Run stage 03 (Data Extraction) first.")
    signature = input_signature(items)
    if is_up_to_date(signature):
        print(f"[curate] {config.CURATED_DIR} is already up to date - nothing to do.")
        return
    kept, removed = curate(items)
    if not kept:
        sys.exit("[curate] No usable images left after curation.")
    write_output(kept, removed, signature)
    print_summary(items, kept, removed)


if __name__ == "__main__":
    main()

"""Stage 03 - extract only the metal and plastic images from the dataset zips.

    <venv python> "03 Data Extraction/extract_data.py"

Output: 01 Data/raw/<source>/<class>/<image>
Idempotent: files already extracted with the right size are skipped, half-written files are
never left behind, and anything in raw/ that the zips do not account for is removed.
"""
from __future__ import annotations

import os
import shutil
import sys
import zipfile
from pathlib import PurePosixPath

import config


def select_entries(archive: zipfile.ZipFile, zip_name: str) -> dict[tuple[str, str], zipfile.ZipInfo]:
    """Return {(class, file name): zip entry} for the images we want."""
    selected: dict[tuple[str, str], zipfile.ZipInfo] = {}
    for info in archive.infolist():
        if info.is_dir():
            continue
        parts = PurePosixPath(info.filename).parts
        name = parts[-1]
        if any(part.startswith("__MACOSX") for part in parts):
            continue                                   # macOS resource-fork junk
        if name.startswith(".") or "\\" in name:
            continue                                   # .DS_Store, ._files, odd names
        if PurePosixPath(name).suffix.lower() not in config.IMAGE_EXTENSIONS or len(parts) < 2:
            continue
        label = parts[-2].lower()                      # class = name of the parent folder
        if label not in config.CLASSES:
            continue
        key = (label, name)
        if key in selected:
            sys.exit(f"[extract] {zip_name}: two different entries would be saved as {label}/{name}.")
        selected[key] = info
    return selected


def extract_source(source: str, zip_name: str) -> dict[str, int] | None:
    zip_path = config.DATA_DIR / zip_name
    if not zip_path.exists():
        print(f"[extract] MISSING {zip_path}\n          Put the zip in '01 Data' and run again.")
        return None

    counts = {label: 0 for label in config.CLASSES}
    new_files = 0
    with zipfile.ZipFile(zip_path) as archive:
        selected = select_entries(archive, zip_name)
        for (label, name), info in sorted(selected.items()):
            target_dir = config.RAW_DIR / source / label
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / name                 # only the base name is used: no path traversal
            counts[label] += 1
            if target.exists() and target.stat().st_size == info.file_size:
                continue
            partial = target.with_name(name + ".part")
            with archive.open(info) as src, partial.open("wb") as dst:
                shutil.copyfileobj(src, dst)           # zipfile verifies the CRC at the end of the read
            os.replace(partial, target)
            new_files += 1

    # Remove leftovers (interrupted runs, files no longer in the zip) so raw/ mirrors the zip exactly.
    expected = {(label, name) for label, name in selected}
    removed = 0
    for label in config.CLASSES:
        folder = config.RAW_DIR / source / label
        if folder.is_dir():
            for path in folder.iterdir():
                if path.is_file() and (label, path.name) not in expected:
                    path.unlink()
                    removed += 1

    print(f"[extract] {source:<9} " + "  ".join(f"{label}: {n}" for label, n in counts.items())
          + f"   (new: {new_files}, already there: {sum(counts.values()) - new_files}, removed: {removed})")
    return counts


def main() -> None:
    results = [extract_source(source, zip_name) for source, zip_name in config.SOURCES.items()]
    if any(result is None for result in results):
        sys.exit(1)
    totals = {label: sum(r[label] for r in results) for label in config.CLASSES}
    print("[extract] total   " + "  ".join(f"{label}: {n}" for label, n in totals.items()))


if __name__ == "__main__":
    main()

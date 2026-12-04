"""Stage 05 - split the curated dataset into train / val / test (stratified, seeded).

    <venv python> "05 Data Splitting/split_data.py"

Output: 01 Data/processed/{train,val,test}/{metal,plastic}/ + splits.csv.
The split is a pure function of manifest.csv, the ratios and the seed, so it is reproducible.
Idempotent: built in "processed.tmp" and swapped in only when complete; if the inputs are
unchanged nothing is touched (augmented files added by stage 06 are left in place).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import shutil
import sys
from collections import defaultdict

import config

STATE_FILE = "split_state.json"
COLUMNS = ["filename", "label", "split", "source", "original_name", "sha256"]


def read_manifest() -> list[dict]:
    path = config.CURATED_DIR / "manifest.csv"
    if not path.exists():
        sys.exit(f"[split] {path} not found. Run stage 04 (Dataset Curation) first.")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def signature() -> str:
    digest = hashlib.sha256((config.CURATED_DIR / "manifest.csv").read_bytes())
    digest.update(repr((sorted(config.SPLIT_RATIOS.items()), config.SEED)).encode())
    return digest.hexdigest()


def make_split(rows: list[dict]) -> list[dict]:
    if abs(sum(config.SPLIT_RATIOS.values()) - 1) > 1e-9:
        sys.exit("[split] SPLIT_RATIOS must sum to 1.")
    by_label = defaultdict(list)
    for row in rows:
        by_label[row["label"]].append(row)

    result = []
    for label in config.CLASSES:
        items = sorted(by_label[label], key=lambda r: r["sha256"])      # stable base order
        random.Random(f"{config.SEED}:{label}").shuffle(items)
        n = len(items)
        n_train = round(n * config.SPLIT_RATIOS["train"])
        n_val = round(n * config.SPLIT_RATIOS["val"])
        bounds = {"train": (0, n_train), "val": (n_train, n_train + n_val), "test": (n_train + n_val, n)}
        for split, (start, stop) in bounds.items():
            if stop - start < 1:
                sys.exit(f"[split] class '{label}' has too few images for the '{split}' split.")
            result += [{**row, "split": split} for row in items[start:stop]]
    return result


def expected_files(assignments: list[dict]) -> set:
    return {(a["split"], a["label"], a["filename"]) for a in assignments}


def is_up_to_date(sig: str, assignments: list[dict]) -> bool:
    state_path = config.PROCESSED_DIR / STATE_FILE
    try:
        if json.loads(state_path.read_text(encoding="utf-8")).get("signature") != sig:
            return False
    except (OSError, ValueError):
        return False
    expected = expected_files(assignments)
    for split, label, filename in expected:
        if not (config.PROCESSED_DIR / split / label / filename).is_file():
            return False
    for split in config.SPLITS:                         # stale originals (not augmented ones) -> rebuild
        for label in config.CLASSES:
            folder = config.PROCESSED_DIR / split / label
            if folder.is_dir():
                for path in folder.iterdir():
                    if (split, label, path.name) not in expected and not config.AUGMENTED_NAME.search(path.name):
                        return False
    return True


def write_output(assignments: list[dict], sig: str) -> None:
    tmp = config.PROCESSED_DIR.with_name(config.PROCESSED_DIR.name + ".tmp")
    old = config.PROCESSED_DIR.with_name(config.PROCESSED_DIR.name + ".old")
    shutil.rmtree(tmp, ignore_errors=True)
    for split in config.SPLITS:
        for label in config.CLASSES:
            (tmp / split / label).mkdir(parents=True)
    for a in assignments:
        shutil.copyfile(config.CURATED_DIR / a["label"] / a["filename"], tmp / a["split"] / a["label"] / a["filename"])

    ordered = sorted(assignments, key=lambda a: (config.SPLITS.index(a["split"]), a["label"], a["filename"]))
    with (tmp / "splits.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered)
    (tmp / STATE_FILE).write_text(json.dumps({"signature": sig, "seed": config.SEED,
                                              "ratios": config.SPLIT_RATIOS}, indent=2), encoding="utf-8")

    shutil.rmtree(old, ignore_errors=True)
    if config.PROCESSED_DIR.exists():
        os.replace(config.PROCESSED_DIR, old)
    os.replace(tmp, config.PROCESSED_DIR)
    shutil.rmtree(old, ignore_errors=True)


def print_summary(assignments: list[dict]) -> None:
    total = len(assignments)
    print(f"[split] {'split':<6}" + "".join(f"{label:>9}" for label in config.CLASSES) + f"{'total':>9}{'share':>8}")
    for split in config.SPLITS:
        counts = [sum(1 for a in assignments if a["split"] == split and a["label"] == label) for label in config.CLASSES]
        print(f"[split] {split:<6}" + "".join(f"{c:>9}" for c in counts) + f"{sum(counts):>9}{sum(counts) / total:>8.1%}")
    print(f"[split] output: {config.PROCESSED_DIR}")


def main() -> None:
    rows = read_manifest()
    assignments = make_split(rows)
    assert len({a["sha256"] for a in assignments}) == len(assignments), "duplicate image content in manifest"
    sig = signature()
    if is_up_to_date(sig, assignments):
        print(f"[split] {config.PROCESSED_DIR} is already up to date - nothing to do.")
        print_summary(assignments)
        return
    write_output(assignments, sig)
    print_summary(assignments)


if __name__ == "__main__":
    main()

# 04 Dataset Curation

**Purpose:** turn the raw extracted images into one clean **mini dataset** with two classes: `metal` and `plastic`.

- **Input:** `01 Data/raw/`
- **Output:** `01 Data/curated/metal/`, `01 Data/curated/plastic/`, plus:
  - `manifest.csv`: one row per kept image (new name, source, original name, class, hashes, size)
  - `removed.csv`: every dropped image, the reason, and which image it was matched with
  - `curation_state.json`: fingerprint of the input, used to skip work when nothing changed

**Run:**

```powershell
.\run_pipeline.bat 04
```

Files: `config.py` (thresholds and paths), `curate_dataset.py` (the stage).

**Steps**
1. **Validate:** fully decode every image with Pillow; drop unreadable, truncated or tiny (< 32 px) files.
2. **Exact duplicates:** byte-identical files (same SHA-256) are kept once.
3. **Near duplicates:** the same photo re-saved, resized or slightly re-cropped is found with a perceptual hash (`imagehash`, 16x16 bits). Images whose hashes differ by 10 bits or fewer count as the same picture; the highest-resolution copy is kept. The threshold (`NEAR_DUPLICATE_MAX_BITS` in `config.py`) was checked by eye on the borderline pairs: removed pairs were true duplicates, and the closest *kept* pairs (12-16 bits) were different objects.
4. **Label conflicts:** a picture that appears as both metal and plastic loses both copies (the label cannot be trusted).
5. **Rename** kept files to `<class>_<sha12>.jpg`, so re-runs produce identical names. JPEGs are copied byte-for-byte; anything else is re-encoded as RGB JPEG.

Not detected: duplicates that are rotated or mirrored.

**Why before splitting:** de-duplicating first guarantees the same photo cannot end up in both train and test (data leakage).

**Idempotent:** output is built in `curated.tmp` and swapped in only when complete. If the raw files and settings are unchanged it does nothing; deleting `curated/` and re-running gives a byte-identical `manifest.csv`.

**Result on the current data:** 2526 raw images -> 887 exact duplicates and 6 near duplicates removed (TrashNet is almost entirely contained in the Kaggle set), no label conflicts, nothing unreadable -> **1633 kept: 766 metal, 867 plastic**.

**Status:** implemented and tested.

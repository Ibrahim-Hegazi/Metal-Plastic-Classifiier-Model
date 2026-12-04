# 03 Data Extraction

**Purpose:** unzip the datasets, keeping **only the metal and plastic images**.

- **Input:** the zips in `01 Data/` (`hugging-face-dataset.zip`, `kaggle-dataset.zip`).
- **Output:** `01 Data/raw/<source>/metal/` and `01 Data/raw/<source>/plastic/` (`<source>` = `trashnet`, `kaggle`).

**Run** (with the venv from `02 Environment Setup`):

```powershell
.\run_pipeline.bat 03
```

Files: `config.py` (paths, classes, zip names), `extract_data.py` (the stage).

**How it works**
- Reads the zip index and extracts only entries whose parent folder is `metal` or `plastic`. Everything else (other classes, `__MACOSX`, `.DS_Store`) is never written to disk.
- Uses only each file's base name, so a malicious archive path cannot write outside `raw/`.
- Writes each file under a temporary `.part` name and renames it when complete, so an interrupted run never leaves half-written images.
- **Idempotent:** a file that already exists with the right size is skipped; leftovers not in the zip are removed, so `raw/` always mirrors the zips.

**Result on the current data:** TrashNet 410 metal + 482 plastic, Kaggle 769 metal + 865 plastic = **1179 metal, 1347 plastic**.

**Status:** implemented and tested (second run changes nothing).

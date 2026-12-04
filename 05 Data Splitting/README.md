# 05 Data Splitting

**Purpose:** divide the curated dataset into **train / validation / test**.

- **Input:** `01 Data/curated/` (`manifest.csv` + images)
- **Output:** `01 Data/processed/{train,val,test}/{metal,plastic}/`, `splits.csv` (image -> split) and `split_state.json`.

**Run:**

```powershell
.\run_pipeline.bat 05
```

Files: `config.py` (ratios, seed, paths), `split_data.py` (the stage).

**How it works**
- **Stratified:** each class is split on its own, so metal and plastic have the same proportions in every split. Default 70 / 15 / 15, seed 42 (both in `config.py`).
- The split depends only on `manifest.csv`, the ratios and the seed, so it is reproducible. `splits.csv` records where every image went.
- Because stage 04 already removed duplicates, the same picture cannot appear in two splits (checked: zero overlap between train, val and test).
- Files are copied, not moved, so `curated/` stays intact.

**Idempotent:** built in `processed.tmp` and swapped in when complete. If the inputs are unchanged it does nothing, and it leaves augmented files from stage 06 alone. If the inputs change, `processed/` is rebuilt and **stage 06 must be re-run**.

**Result on the current data:**

| split | metal | plastic | total |
|---|---|---|---|
| train | 536 | 607 | 1143 |
| val | 115 | 130 | 245 |
| test | 115 | 130 | 245 |

**Status:** implemented and tested.

# 06 Data Augmentation

**Purpose:** enlarge the **training split only** with realistic variations of its own images.

- **Input:** `01 Data/processed/train/` and `splits.csv`
- **Output:** augmented copies written next to the originals in `01 Data/processed/train/<class>/` as `<name>__aug<N>.jpg`, plus `augmentation.csv` (which original each copy came from).

**Run:**

```powershell
.\run_pipeline.bat 06
```

Files: `config.py` (copies per image, balancing, seed), `augment_data.py` (the stage).

**How it works**
- Every training image gets 2 augmented copies (`COPIES_PER_IMAGE`). The smaller class (metal) then gets extra copies until both classes are the same size.
- Transforms (torchvision `transforms.v2`): random zoom/crop that keeps the original aspect ratio, horizontal flip, rare vertical flip, brightness/contrast/saturation jitter, a tiny hue shift, occasional blur. No rotation or padding, so there are no artificial black corners, and the hue shift is minimal because colour helps tell metal from plastic.
- **Validation and test images are never read or written**, so reported accuracy is measured on real, untouched photos.
- Each file's randomness is seeded from its own name, so every augmented image is reproducible.

**Idempotent:** the list of augmented files is a pure function of the train originals and `config.py`. Existing files are skipped, stale ones (from an older plan or an interrupted run) are deleted. Deleting `processed/` and re-running stages 05 and 06 reproduces every image byte-for-byte. If you change the transforms in `build_transform`, bump `AUG_RECIPE` and delete the old `__aug` files.

**Result on the current data:** train grows from 1143 to **3642 images** (metal 536 + 1285 augmented = 1821, plastic 607 + 1214 augmented = 1821).

**Status:** implemented and tested.

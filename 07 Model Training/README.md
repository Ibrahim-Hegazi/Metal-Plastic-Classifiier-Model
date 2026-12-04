# 07 Model Training

**Purpose:** train the three models on the same data under the same settings, so the comparison is fair.

| Model | Library | Starting weights |
|---|---|---|
| YOLO11n-cls | Ultralytics | `yolo11n-cls.pt` |
| ResNet18 | torchvision | ImageNet |
| EfficientNet-B0 | torchvision | ImageNet |

- **Input:** `01 Data/processed/train` and `val`; pretrained weights found through `02 Environment Setup/pretrained_weights/manifest.json`. The **test split is never used here.**
- **Output:** `10 Outputs/models/<model>/`: `best` and `last` weights, per-epoch metrics, and `result.json` (what stage 08 reads).

**Run:**

```powershell
.\run_pipeline.bat 07
```

Extra options (advanced) go to the script itself, run with the project's virtual-environment Python (its path is printed by `python ".\02 Environment Setup\setup_config.py"`): `--models resnet18` (only some models), `--force` (retrain even if finished), `--smoke` (1-epoch dry run written to `10 Outputs/_smoke`, never touches real results).

Files: `config.py` (every hyper-parameter), `train_models.py` (runner, skip/resume logic, `result.json`), `train_torchvision.py` (ResNet18 / EfficientNet-B0 loop), `train_yolo.py` (YOLO wrapper).

**Same conditions for all three** (all in `config.py`): same split, seed 42, image size 224, batch 32, up to 30 epochs, AdamW with learning rate 3e-4, cosine decay, early stopping after 8 epochs without improvement, mixed precision on the GPU (fits the 4 GB card).

**Recipe v2: reducing overfitting** (v1 reached ~100% train accuracy and ~0 train loss, i.e. the nets memorised the 1143 training photos). Changes, chosen from the causes and judged on the validation split only:
- weight decay 1e-4 -> 0.05 and a classifier-head dropout of 0.3 (all three models);
- torchvision models: label smoothing 0.1, and *fresh* random crop / flip / mild colour jitter every epoch (the stage-06 copies are fixed files that can be memorised); the saved epoch is the one with the lowest validation **loss**, a steadier signal than accuracy on 245 images;
- YOLO: its built-in augmentation kept but made realistic (no colour-inverting RandAugment policy, no erasing boxes, milder colour jitter and crop). Ultralytics 8.4 has no label-smoothing option, so that one regulariser applies to the torchvision models only.

The v1 numbers quoted below come from the earlier run (its files have since been deleted). A complete rerun of the v2 recipe from scratch reproduced the same saved epochs and accuracies.

**Idempotent**
- A finished model whose recipe and data are unchanged is **skipped**.
- An interrupted model **resumes** from its last checkpoint (tested for all three: kill the run, run again, training continues from the next epoch).
- If the recipe (`config.py`) or the data (stages 05/06) changed, that model is retrained from scratch.

**Notes**
- Ultralytics usage reporting is switched off (`sync=False`), and anything it writes on its own (default runs, demo datasets) is redirected into `10 Outputs/_ultralytics_scratch`.
- Safeguard: after a YOLO run, `train_yolo.py` checks that `args.yaml` says the data was `01 Data/processed` and fails otherwise. (Ultralytics falls back to a demo dataset, ImageNet-10 with goldfish and so on, when it is given no data. This happened once in a dry run, before resume was fixed, and left a stray `runs/` folder, now removed; it never touched the real results.)
- The `train_batch*.jpg` images in each YOLO folder show what the network actually sees, including Ultralytics' built-in augmentation (random erasing boxes, colour inversion/posterize effects).
- This project's torchvision is the CPU-only build (Windows Smart App Control blocks the CUDA one, see `02 Environment Setup`). Ultralytics needs `nms` once during its final validation, so `train_yolo.py` runs that single call on the CPU. Training itself runs on the GPU.

**Result of the full run** (validation split, 245 images, so one image is about 0.4 points):

| Model | Val acc v1 -> v2 | Saved epoch (v2) | Epochs run (v2, early stop) | Time (v2) |
|---|---|---|---|---|
| YOLO11n-cls | 97.96% -> 98.37% | 5 | 13 | 117 s |
| ResNet18 | 98.37% -> 99.59% | 11 | 19 | 182 s |
| EfficientNet-B0 | 99.59% -> 99.18% | 11 | 19 | 280 s |

Validation accuracy did not drop for any model beyond one image (0.4 points). These numbers were used to pick each model's saved epoch, so they are slightly optimistic. The honest comparison is on the untouched test split in stage 08.

**Status:** implemented and tested; all three models trained.

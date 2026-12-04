# How to run the project (Windows)

## Before you start
- Windows 10/11, 64-bit. Internet access. About **6 GB** of free disk space (PyTorch alone is ~2.6 GB) and ~1 GB more for data and models.
- VS Code and Git. Python is installed for you if it is missing (3.12.3, current user only, no admin rights).
- A GPU is optional. With an NVIDIA GPU the environment installs the CUDA build of PyTorch and training takes about 10 minutes. **On a CPU-only laptop training works but is much slower (expect hours).**
- The two dataset archives, **named exactly**, placed in the `01 Data` folder (do not unzip them):
  - `hugging-face-dataset.zip` (TrashNet, folder `dataset-resized/` inside)
  - `kaggle-dataset.zip` (Garbage Classification, folder `garbage_classification/` inside)

## Step by step
1. Clone the repository and open the folder in VS Code (**File > Open Folder**).
2. Put the two zips into `01 Data/`.
3. Open a terminal in VS Code (**Terminal > New Terminal**, PowerShell) at the repository root.
4. Run everything in one go:

   ```powershell
   .\run_pipeline.bat
   ```

   First run: ~10 minutes for the environment (mostly downloads) plus ~15 minutes of work and training.
   If it stops, fix the message it shows and run the same command again: every stage skips what is already done.
5. Look at the results in `10 Outputs/reports/` (start with `summary.md`, `comparison.png`, `confusion_matrices.png`).
6. Try the models yourself: `.\run_pipeline.bat 09`, then open http://127.0.0.1:8000 and upload an image. (Stage 09 is not part of the "run everything" command because the server keeps running until you press Ctrl+C.)

## Running stage by stage (manual)
Run them in this order; each one only needs the one before it. A stage can be re-run any time.

| Stage | Command | What you get |
|---|---|---|
| 02 Environment | `.\run_pipeline.bat 02` | Python 3.12.3, virtual environment, packages, pretrained weights |
| 03 Extraction | `.\run_pipeline.bat 03` | only metal + plastic images in `01 Data/raw` |
| 04 Curation | `.\run_pipeline.bat 04` | cleaned, de-duplicated dataset in `01 Data/curated` |
| 05 Splitting | `.\run_pipeline.bat 05` | train / val / test in `01 Data/processed` |
| 06 Augmentation | `.\run_pipeline.bat 06` | augmented copies in `processed/train` only |
| 07 Training | `.\run_pipeline.bat 07` | three trained models in `10 Outputs/models` |
| 08 Evaluation | `.\run_pipeline.bat 08` | reports in `10 Outputs/reports` |
| 09 Web demo | `.\run_pipeline.bat 09` | local page at http://127.0.0.1:8000 to upload an image (Ctrl+C stops it) |

Several at once works too: `.\run_pipeline.bat 05 06 07`.

In VS Code, after stage 02 pick the interpreter once (**Ctrl+Shift+P > Python: Select Interpreter**). Stage 02 already writes this setting to `.vscode/settings.json`, so it is normally automatic.

## What the setup changes on your computer
- Installs Python 3.12.3 (current user) only if no suitable 3.12 exists, and adds it to your **user** PATH if needed.
- Creates a virtual environment (`<project>\.venv`, or `%USERPROFILE%\.venvs\metal-plastic-classifier` if the project is inside OneDrive).
- Downloads: the Python installer (python.org, signature checked), PyTorch and packages (download.pytorch.org and PyPI, versions pinned), pretrained weights (download.pytorch.org, hash checked; GitHub releases of Ultralytics).
- Runs PowerShell with `-ExecutionPolicy Bypass` for the two runner scripts only; no system policy is changed.
- Deletes only folders the pipeline itself generates inside the project (`curated`, `processed`, `10 Outputs/models/...`, temporary `*.tmp`).

## Troubleshooting
- **"Smart App Control" / "Application Control policy has blocked this file"**: Windows blocks an unsigned library. Setup works around the known case (torchvision). Do not turn the feature off; open an issue with the file name instead.
- **A stage says an earlier stage is missing**: run the earlier stage (the message names it).
- **Out of GPU memory in stage 07**: lower `BATCH_SIZE` in `07 Model Training/config.py` (then the models retrain).
- **Start a stage from scratch**: delete its output folder (for example `01 Data/processed`) and run the stage again.

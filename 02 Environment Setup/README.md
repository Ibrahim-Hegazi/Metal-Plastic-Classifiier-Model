# 02 Environment Setup

**Purpose:** get a machine from nothing to a ready-to-train environment with one command. Safe to re-run: each step skips work that is already done.

**Run (from a VS Code terminal):**

```powershell
& ".\02 Environment Setup\run_setup.bat"
```

| Step | File | What it does |
|---|---|---|
| 1 | `step1_ensure_python.ps1` | Finds Python 3.12.3+ (3.12.x); if missing, downloads and installs it per-user (signature-checked) and adds it to PATH |
| 2 | `step2_create_venv.py` | Creates the virtual environment and points VS Code at it (`.vscode/settings.json`) |
| 3 | `step3_install_packages.py` | Installs torch/torchvision (CUDA or CPU, auto-detected), then `requirements.txt` |
| 4 | `step4_download_models.py` | Downloads YOLO11n-cls, ResNet18, EfficientNet-B0 weights into `pretrained_weights/` + `manifest.json` |
| 5 | `step5_verify_environment.py` | Smoke test: versions, imports, GPU, weights load |

Supporting files: `setup_config.py` (shared constants), `requirements.txt` (pinned packages), `run_setup.ps1` / `run_setup.bat` (runner; the .bat bypasses the PowerShell execution policy for this script only).

**Good to know**
- Windows only (the Python installer step is PowerShell). Needs internet and about 6 GB of free disk space (torch is ~2.6 GB).
- Venv location: `<project>\.venv`, except when the project sits inside OneDrive, where it goes to `%USERPROFILE%\.venvs\metal-plastic-classifier` so OneDrive does not sync tens of thousands of files. Override with env var `MPC_VENV_DIR`. The other stages find it automatically (`run_pipeline.bat`).
- Step 1 adds Python to your **user** PATH if the right 3.12 is not already first (no admin rights needed).
- Ultralytics' own settings file is kept inside the project (`10 Outputs/_ultralytics_scratch/config`), so your personal Ultralytics configuration is never read or changed.
- Force CPU torch with env var `TORCH_BACKEND=cpu`.
- If Windows Smart App Control blocks torchvision's CUDA extension, step 3 falls back to the PyPI build automatically. pandas is deliberately not used (blocked for the same reason).
- Later pipeline stages find the weights through `pretrained_weights/manifest.json`.

**Status:** implemented and verified.

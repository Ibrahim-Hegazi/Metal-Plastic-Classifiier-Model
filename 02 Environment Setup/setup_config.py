"""Shared constants and helpers for the environment-setup steps (stdlib only).

Running this file directly prints the venv interpreter path; run_setup.ps1 uses that.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------- paths
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
REQUIREMENTS_FILE = HERE / "requirements.txt"
WEIGHTS_DIR = HERE / "pretrained_weights"
WEIGHTS_MANIFEST = WEIGHTS_DIR / "manifest.json"
# Ultralytics keeps a per-user settings file. Pointing YOLO_CONFIG_DIR here keeps it inside the project,
# so running this pipeline never reads or changes the user's own Ultralytics settings.
ULTRALYTICS_CONFIG_DIR = PROJECT_ROOT / "10 Outputs" / "_ultralytics_scratch" / "config"


def isolate_ultralytics_settings() -> None:
    """Call before the first `import ultralytics`."""
    os.environ["YOLO_CONFIG_DIR"] = str(ULTRALYTICS_CONFIG_DIR)
    ULTRALYTICS_CONFIG_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- python
REQUIRED_PYTHON = (3, 12, 3)  # exact minimum; any newer 3.12.x patch is accepted


def _under_onedrive(path: Path) -> bool:
    bases = [os.environ.get(v) for v in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial")]
    for base in filter(None, bases):
        try:
            path.resolve().relative_to(Path(base).resolve())
            return True
        except ValueError:
            continue
    return False


def _default_venv_dir() -> Path:
    """Keep the venv out of OneDrive: torch makes it several GB / ~40k files, which OneDrive
    would sync (slowly) and can 'dehydrate' (breaking imports). Elsewhere use <project>/.venv."""
    override = os.environ.get("MPC_VENV_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if _under_onedrive(PROJECT_ROOT):
        # Not under AppData: packaged apps (e.g. the Claude desktop app) get AppData writes
        # redirected to a private folder that VS Code would not see.
        return Path.home() / ".venvs" / "metal-plastic-classifier"
    return PROJECT_ROOT / ".venv"


VENV_DIR = _default_venv_dir()
_BIN = "Scripts" if os.name == "nt" else "bin"
VENV_PYTHON = VENV_DIR / _BIN / ("python.exe" if os.name == "nt" else "python")

# --------------------------------------------------------------------------- torch
# Pinned pair. Wheels come from download.pytorch.org because PyPI only has CPU torch on Windows.
TORCH_VERSION = "2.9.1"
TORCHVISION_VERSION = "0.24.1"
TORCH_INDEX_URL = "https://download.pytorch.org/whl/{backend}"

_NVIDIA_SMI_FALLBACKS = (
    r"C:\Windows\System32\nvidia-smi.exe",
    r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
)


def detect_torch_backend() -> str:
    """Return 'cu128', 'cu126' or 'cpu'. Override with env var TORCH_BACKEND (e.g. cpu)."""
    override = os.environ.get("TORCH_BACKEND")
    if override:
        return override.strip().lower()
    smi = shutil.which("nvidia-smi") or next((p for p in _NVIDIA_SMI_FALLBACKS if Path(p).exists()), None)
    if not smi:
        return "cpu"
    try:
        out = subprocess.run([smi], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return "cpu"
    match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out)
    if not match:
        return "cpu"
    cuda = (int(match.group(1)), int(match.group(2)))
    if cuda >= (12, 8):
        return "cu128"
    if cuda >= (12, 0):
        return "cu126"  # CUDA 12.x minor-version compatibility lets 12.6 wheels run on older 12.x drivers
    return "cpu"  # torch 2.9 has no CUDA 11 wheels


# --------------------------------------------------------------------------- pretrained models
@dataclass(frozen=True)
class PretrainedModel:
    name: str      # short id used across the pipeline
    source: str    # "ultralytics" or "torchvision"
    ref: str       # ultralytics weights file name, or torchvision weights enum name


PRETRAINED_MODELS = (
    PretrainedModel("yolo11n-cls", "ultralytics", "yolo11n-cls.pt"),
    PretrainedModel("resnet18", "torchvision", "ResNet18_Weights"),
    PretrainedModel("efficientnet_b0", "torchvision", "EfficientNet_B0_Weights"),
)


# --------------------------------------------------------------------------- logging
def log(tag: str, message: str) -> None:
    print(f"[{tag}] {message}", flush=True)


if __name__ == "__main__":
    print(VENV_PYTHON)
    sys.exit(0)

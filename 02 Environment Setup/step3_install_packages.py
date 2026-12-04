"""Step 3 - install packages into the venv (run with the VENV's python).

Order matters: torch/torchvision first (CUDA or CPU wheels from download.pytorch.org), then
requirements.txt. ultralytics would otherwise pull the CPU-only torch from PyPI.
Idempotent: pip only changes what is missing or at the wrong version.
"""
from __future__ import annotations

import importlib.metadata as md
import subprocess
import sys

import setup_config as cfg

TAG = "packages"


def installed_version(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def pip(*args: str) -> None:
    command = [sys.executable, "-m", "pip", "--disable-pip-version-check", *args]
    if subprocess.run(command).returncode != 0:
        sys.exit(f"[{TAG}] pip failed: {' '.join(args)}")


def torchvision_imports() -> tuple[bool, str]:
    """torchvision must import in a fresh interpreter (its C extension can be blocked by Windows)."""
    result = subprocess.run(
        [sys.executable, "-c", "import torchvision; from torchvision.ops import nms"],
        capture_output=True, text=True,
    )
    return result.returncode == 0, result.stderr.strip().splitlines()[-1] if result.stderr.strip() else ""


def ensure_working_torchvision() -> None:
    ok, error = torchvision_imports()
    if ok:
        return
    cfg.log(TAG, f"WARNING: torchvision does not import ({error}).")
    cfg.log(TAG, "Windows Smart App Control / App Control can block torchvision's unsigned CUDA extension. "
                 "Falling back to the widely-distributed PyPI build (CPU ops; torch itself keeps using the GPU).")
    pip("install", f"torchvision=={cfg.TORCHVISION_VERSION}", "--no-deps", "--force-reinstall",
        "--index-url", "https://pypi.org/simple")
    ok, error = torchvision_imports()
    if not ok:
        sys.exit(f"[{TAG}] torchvision still cannot be imported: {error}")


def install_torch() -> str:
    backend = cfg.detect_torch_backend()
    torch_spec = f"{cfg.TORCH_VERSION}+{backend}"
    # torchvision's local tag (+cu126 / +cpu) is ignored when checking: the fallback build is +cpu.
    torch_ok = installed_version("torch") == torch_spec
    vision_ok = (installed_version("torchvision") or "").split("+")[0] == cfg.TORCHVISION_VERSION
    if torch_ok and vision_ok:
        cfg.log(TAG, f"torch {torch_spec} and torchvision {cfg.TORCHVISION_VERSION} already installed.")
    else:
        vision_spec = f"{cfg.TORCHVISION_VERSION}+{backend}"
        cfg.log(TAG, f"Installing torch {torch_spec} + torchvision {vision_spec} (backend: {backend}) - large download.")
        pip("install", f"torch=={torch_spec}", f"torchvision=={vision_spec}",
            "--index-url", cfg.TORCH_INDEX_URL.format(backend=backend))
    ensure_working_torchvision()
    return backend


def main() -> None:
    if sys.prefix == sys.base_prefix:
        sys.exit(f"[{TAG}] Must run inside the virtual environment (use {cfg.VENV_PYTHON}).")
    backend = install_torch()
    cfg.log(TAG, f"Installing {cfg.REQUIREMENTS_FILE.name}")
    pip("install", "-r", str(cfg.REQUIREMENTS_FILE))
    pip("check")
    cfg.log(TAG, f"All packages installed (torch backend: {backend}).")


if __name__ == "__main__":
    main()

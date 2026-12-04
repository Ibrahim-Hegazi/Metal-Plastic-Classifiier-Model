"""Step 4 - download the pretrained weights for the three compared models (run with the venv python).

Weights land in "02 Environment Setup/pretrained_weights/" and a manifest.json maps each model
name to its file, so later pipeline stages never hard-code download locations.

Idempotent: an existing file is only trusted if it passes an integrity check
(sha256 prefix for torchvision, a real load for YOLO); otherwise it is replaced.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

import setup_config as cfg

TAG = "models"


# --------------------------------------------------------------------------- torchvision
def _sha256_matches(path: Path, prefix: str) -> bool:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().startswith(prefix)


def ensure_torchvision(model: cfg.PretrainedModel) -> Path:
    import torch
    import torchvision.models as tv_models

    weights = getattr(tv_models, model.ref).IMAGENET1K_V1
    filename = Path(urlparse(weights.url).path).name           # e.g. resnet18-f37072fd.pth
    prefix = Path(filename).stem.rsplit("-", 1)[-1]            # torchvision embeds the sha256 prefix
    target = cfg.WEIGHTS_DIR / filename

    if target.exists() and _sha256_matches(target, prefix):
        cfg.log(TAG, f"{model.name}: already downloaded and verified ({filename}).")
        return target
    target.unlink(missing_ok=True)
    cfg.log(TAG, f"{model.name}: downloading {weights.url}")
    torch.hub.download_url_to_file(weights.url, str(target), hash_prefix=prefix, progress=True)
    cfg.log(TAG, f"{model.name}: downloaded and verified ({filename}).")
    return target


# --------------------------------------------------------------------------- ultralytics
def _yolo_loads(path: Path) -> bool:
    cfg.isolate_ultralytics_settings()
    from ultralytics import YOLO
    try:
        return YOLO(str(path)).task == "classify"
    except Exception:  # corrupt / truncated file
        return False


def ensure_ultralytics(model: cfg.PretrainedModel) -> Path:
    cfg.isolate_ultralytics_settings()
    from ultralytics.utils.downloads import attempt_download_asset

    target = cfg.WEIGHTS_DIR / model.ref
    if target.exists() and _yolo_loads(target):
        cfg.log(TAG, f"{model.name}: already downloaded and verified ({target.name}).")
        return target
    target.unlink(missing_ok=True)
    cfg.log(TAG, f"{model.name}: downloading {model.ref} from the Ultralytics release assets")
    attempt_download_asset(target)
    if not (target.exists() and _yolo_loads(target)):
        sys.exit(f"[{TAG}] {model.name}: download finished but {target} is not a valid YOLO classification checkpoint.")
    cfg.log(TAG, f"{model.name}: downloaded and verified ({target.name}).")
    return target


# --------------------------------------------------------------------------- main
def main() -> None:
    if sys.prefix == sys.base_prefix:
        sys.exit(f"[{TAG}] Must run inside the virtual environment (use {cfg.VENV_PYTHON}).")
    cfg.WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, dict[str, str]] = {}
    for model in cfg.PRETRAINED_MODELS:
        path = ensure_ultralytics(model) if model.source == "ultralytics" else ensure_torchvision(model)
        manifest[model.name] = {"source": model.source, "file": path.name}

    cfg.WEIGHTS_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    cfg.log(TAG, f"Manifest written: {cfg.WEIGHTS_MANIFEST}")


if __name__ == "__main__":
    main()

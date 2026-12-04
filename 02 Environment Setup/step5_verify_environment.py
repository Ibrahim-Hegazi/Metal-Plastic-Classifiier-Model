"""Step 5 - smoke-test the finished environment (run with the venv python). Read-only.

Checks: Python version, key imports, GPU usability (when an NVIDIA GPU exists), and that
every pretrained checkpoint loads into its architecture. Exits non-zero on any failure.
"""
from __future__ import annotations

import importlib
import json
import sys

import setup_config as cfg

TAG = "verify"
failures: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    cfg.log(TAG, f"{'OK  ' if ok else 'FAIL'} {label}{(' - ' + detail) if detail else ''}")
    if not ok:
        failures.append(label)


def check_python() -> None:
    version = sys.version_info[:3]
    check("python", version[:2] == cfg.REQUIRED_PYTHON[:2] and version >= cfg.REQUIRED_PYTHON,
          ".".join(map(str, version)))


def check_imports() -> None:
    cfg.isolate_ultralytics_settings()
    for module in ("torch", "torchvision", "ultralytics", "sklearn", "numpy",
                   "PIL", "imagehash", "matplotlib", "tqdm", "yaml", "cv2"):
        try:
            mod = importlib.import_module(module)
            check(f"import {module}", True, getattr(mod, "__version__", ""))
        except Exception as exc:  # noqa: BLE001 - report any import problem
            check(f"import {module}", False, repr(exc))


def check_gpu() -> None:
    import torch
    expected = cfg.detect_torch_backend() != "cpu"
    if torch.cuda.is_available():
        try:
            x = torch.randn(256, 256, device="cuda")
            torch.cuda.synchronize()
            check("cuda", bool((x @ x).isfinite().all()), torch.cuda.get_device_name(0))
        except Exception as exc:  # noqa: BLE001
            check("cuda", False, repr(exc))
    elif expected:
        check("cuda", False, "NVIDIA GPU detected but torch cannot use it (torch.version.cuda="
                             f"{torch.version.cuda}). Update the NVIDIA driver or set TORCH_BACKEND=cpu.")
    else:
        check("cuda", True, "no NVIDIA GPU / CPU backend - training will run on CPU")


def check_weights() -> None:
    import torch
    import torchvision.models as tv_models
    from ultralytics import YOLO

    if not cfg.WEIGHTS_MANIFEST.exists():
        check("weights manifest", False, f"{cfg.WEIGHTS_MANIFEST} missing - run step 4")
        return
    manifest = json.loads(cfg.WEIGHTS_MANIFEST.read_text(encoding="utf-8"))
    builders = {"resnet18": tv_models.resnet18, "efficientnet_b0": tv_models.efficientnet_b0}
    for model in cfg.PRETRAINED_MODELS:
        entry = manifest.get(model.name)
        path = cfg.WEIGHTS_DIR / entry["file"] if entry else None
        if not path or not path.exists():
            check(f"weights {model.name}", False, "missing - run step 4")
            continue
        try:
            if model.source == "ultralytics":
                check(f"weights {model.name}", YOLO(str(path)).task == "classify", path.name)
            else:
                net = builders[model.name]()
                net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                check(f"weights {model.name}", True, path.name)
        except Exception as exc:  # noqa: BLE001
            check(f"weights {model.name}", False, repr(exc))


def main() -> None:
    check_python()
    check_imports()
    if not any("import torch" in f for f in failures):
        check_gpu()
        check_weights()
    if failures:
        sys.exit(f"[{TAG}] {len(failures)} check(s) failed: {', '.join(failures)}")
    cfg.log(TAG, "Environment is ready.")


if __name__ == "__main__":
    main()

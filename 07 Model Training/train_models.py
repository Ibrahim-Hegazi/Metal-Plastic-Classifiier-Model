"""Stage 07 - train the three models under identical conditions.

    <venv python> "07 Model Training/train_models.py"                 # all models
    <venv python> "07 Model Training/train_models.py" --models resnet18
    <venv python> "07 Model Training/train_models.py" --smoke         # 1-epoch dry run into 10 Outputs/_smoke

Per model, 10 Outputs/models/<model>/ receives best + last weights, per-epoch metrics, and
result.json (what stage 08 reads). Idempotent: a finished model whose recipe and data are
unchanged is skipped; an interrupted one resumes from its last checkpoint; a model whose recipe
or data changed is retrained from scratch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

import config


def weights_file(spec: config.ModelSpec) -> Path:
    manifest = config.WEIGHTS_DIR / "manifest.json"
    if not manifest.exists():
        sys.exit(f"[train] {manifest} not found. Run stage 02 (Environment Setup) first.")
    entry = json.loads(manifest.read_text(encoding="utf-8")).get(spec.name)
    path = config.WEIGHTS_DIR / entry["file"] if entry else None
    if not path or not path.exists():
        sys.exit(f"[train] pretrained weights for {spec.name} are missing. Run stage 02 (Environment Setup).")
    return path


def data_fingerprint() -> str:
    parts = []
    for name in ("split_state.json", "augmentation_state.json"):
        path = config.PROCESSED_DIR / name
        if not path.exists():
            sys.exit(f"[train] {path} not found. Run stages 05 and 06 first.")
        parts.append(path.read_text(encoding="utf-8"))
    return "".join(parts)


def signature(spec: config.ModelSpec, epochs: int) -> str:
    recipe = (spec.name, spec.framework, epochs, config.SEED, config.IMAGE_SIZE, config.BATCH_SIZE, config.PATIENCE,
              config.LEARNING_RATE, config.WEIGHT_DECAY, config.HEAD_DROPOUT, config.LABEL_SMOOTHING,
              config.ONLINE_AUGMENTATION, sorted(config.YOLO_AUGMENT.items(), key=str), config.RECIPE_VERSION,
              weights_file(spec).name)
    return hashlib.sha256((repr(recipe) + data_fingerprint()).encode()).hexdigest()


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def train_one(spec: config.ModelSpec, models_dir: Path, epochs: int, device: torch.device,
              force: bool, stop_after_epoch: int | None) -> dict:
    model_dir = models_dir / spec.name
    sig = signature(spec, epochs)
    result_path = model_dir / "result.json"

    existing = read_json(result_path)
    if existing.get("signature") == sig and not force:
        print(f"[train] {spec.name}: already trained with this recipe and data - skipping "
              f"(best val acc {existing['best_val_accuracy']:.4f}).")
        return existing

    # Anything left from a different recipe/data (or a forced retrain) is discarded; a matching partial run resumes.
    previous_sig = (model_dir / "train_signature.txt").read_text(encoding="utf-8") if (model_dir / "train_signature.txt").exists() else None
    if model_dir.exists() and (force or previous_sig != sig):
        assert models_dir in model_dir.parents          # only ever delete inside the models folder
        shutil.rmtree(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "train_signature.txt").write_text(sig, encoding="utf-8")

    print(f"\n[train] ===== {spec.name} ({spec.framework}) on {device} =====", flush=True)
    if spec.framework == "ultralytics":
        import train_yolo as trainer
    else:
        import train_torchvision as trainer
    facts = trainer.train(spec, weights_file(spec), model_dir, epochs, device, sig, stop_after_epoch)

    result = {"model": spec.name, "framework": spec.framework, "signature": sig, "image_size": config.IMAGE_SIZE,
              "epochs_planned": epochs, "device": str(device), "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              **facts}
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[train] {spec.name}: best val acc {result['best_val_accuracy']:.4f} at epoch {result['best_epoch']} "
          f"({result['epochs_run']} epochs, {result['train_seconds']}s)", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=[m.name for m in config.MODELS], help="train only these")
    parser.add_argument("--force", action="store_true", help="retrain even if a finished result exists")
    parser.add_argument("--smoke", action="store_true", help="dry run (default 1 epoch) into 10 Outputs/_smoke")
    parser.add_argument("--epochs", type=int, help="override the epoch count (only with --smoke)")
    parser.add_argument("--stop-after-epoch", type=int, help="testing aid: stop a torchvision run after N epochs")
    args = parser.parse_args()
    if args.epochs and not args.smoke:
        parser.error("--epochs is only allowed together with --smoke (real runs use config.py)")

    epochs = (args.epochs or 1) if args.smoke else config.EPOCHS
    models_dir = config.SMOKE_MODELS_DIR if args.smoke else config.MODELS_DIR
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = [m for m in config.MODELS if not args.models or m.name in args.models]
    print(f"[train] device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
          + f" | epochs: {epochs} | output: {models_dir}")

    results = [train_one(spec, models_dir, epochs, device, args.force, args.stop_after_epoch) for spec in specs]

    print("\n[train] summary")
    print(f"[train] {'model':<18}{'best val acc':>13}{'best epoch':>11}{'epochs run':>11}{'seconds':>9}")
    for r in results:
        print(f"[train] {r['model']:<18}{r['best_val_accuracy']:>13.4f}{r['best_epoch']:>11}{r['epochs_run']:>11}{r['train_seconds']:>9}")


if __name__ == "__main__":
    main()

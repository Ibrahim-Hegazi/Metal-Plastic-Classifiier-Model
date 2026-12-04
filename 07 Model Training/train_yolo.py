"""Training wrapper for YOLO11n-cls (Ultralytics).

Uses the same data, image size, epochs, batch size, optimizer, learning rate and patience as the
torchvision models. Ultralytics keeps its own built-in online augmentation and preprocessing.
Validation uses processed/val; the test split is never shown to the trainer.
"""
from __future__ import annotations

import csv
import re
import shutil
from pathlib import Path

import config


def _read_results(model_dir: Path) -> list[dict]:
    with (model_dir / "results.csv").open(newline="", encoding="utf-8") as handle:
        return [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(handle)]


def _verify_trained_on_our_data(model_dir: Path) -> None:
    """Safety net: fail loudly if Ultralytics trained on anything but our processed dataset
    (it falls back to a demo dataset such as ImageNet-10 when it is given no data)."""
    args = (model_dir / "args.yaml").read_text(encoding="utf-8")
    match = re.search(r"^data:\s*(.+?)\s*$", args, re.MULTILINE)
    if not match or Path(match.group(1)) != config.PROCESSED_DIR:
        raise RuntimeError(f"YOLO run in {model_dir} was not trained on {config.PROCESSED_DIR} "
                           f"(args.yaml says data: {match.group(1) if match else 'missing'}).")


def _is_resumable(path: Path) -> bool:
    """True only for a mid-training checkpoint. Ultralytics strips the optimizer state from the
    checkpoints of a *finished* run (epoch = -1), and those cannot be resumed."""
    if not path.exists():
        return False
    import torch
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)   # our own file, written by Ultralytics
        return ckpt.get("optimizer") is not None and ckpt.get("epoch", -1) >= 0
    except Exception:                                                     # noqa: BLE001 - corrupt file
        return False


def _nms_cpu_fallback() -> None:
    """This project's torchvision is the CPU-only PyPI build (Windows Smart App Control blocks the
    CUDA one, see 02 Environment Setup), which has no CUDA kernel for nms. Ultralytics still calls
    it once in its end-of-training validation warm-up, so run NMS on the CPU when given CUDA tensors.
    Classification itself never needs NMS."""
    import torchvision

    original = torchvision.ops.nms

    def nms(boxes, scores, iou_threshold):
        if boxes.is_cuda:
            return original(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)
        return original(boxes, scores, iou_threshold)

    torchvision.ops.nms = nms


def train(spec: config.ModelSpec, weights_file: Path, model_dir: Path, epochs: int, device,
          signature: str, stop_after_epoch: int | None = None) -> dict:
    import os

    # Keep Ultralytics' settings file inside the project (must be set before the first import).
    os.environ["YOLO_CONFIG_DIR"] = str(config.ULTRALYTICS_DIR / "config")
    (config.ULTRALYTICS_DIR / "config").mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO, settings

    if stop_after_epoch is not None:
        raise SystemExit("--stop-after-epoch is only supported for the torchvision models")
    # No anonymous usage reporting; anything Ultralytics writes on its own (default runs, demo
    # datasets, helper weights) goes into 10 Outputs instead of the current working directory.
    settings.update({"sync": False,
                     "runs_dir": str(config.ULTRALYTICS_DIR / "runs"),
                     "datasets_dir": str(config.ULTRALYTICS_DIR / "datasets"),
                     "weights_dir": str(config.ULTRALYTICS_DIR / "weights")})
    _nms_cpu_fallback()

    last = model_dir / "weights" / "last.pt"
    model = None
    if _is_resumable(last):                             # resume an interrupted run
        print(f"[{spec.name}] resuming from {last}", flush=True)
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        # Nothing to resume (or only a finished/stripped checkpoint): start clean so no stale
        # files from an earlier attempt survive.
        shutil.rmtree(model_dir, ignore_errors=True)
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "train_signature.txt").write_text(signature, encoding="utf-8")
        model = YOLO(str(weights_file))
        model.train(
            data=str(config.PROCESSED_DIR), epochs=epochs, imgsz=config.IMAGE_SIZE, batch=config.BATCH_SIZE,
            workers=config.WORKERS, seed=config.SEED, device=0 if device.type == "cuda" else "cpu",
            project=str(model_dir.parent), name=model_dir.name, exist_ok=True, pretrained=True,
            optimizer="AdamW", lr0=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY,
            warmup_epochs=1, cos_lr=True, patience=config.PATIENCE, plots=True, verbose=True,
            dropout=config.HEAD_DROPOUT, **config.YOLO_AUGMENT,
        )

    _verify_trained_on_our_data(model_dir)
    rows = _read_results(model_dir)
    key = "metrics/accuracy_top1"
    best = max(rows, key=lambda r: float(r[key]))
    return {"best_weights": "weights/best.pt", "last_weights": "weights/last.pt",
            "best_val_accuracy": float(best[key]), "best_epoch": int(float(best["epoch"])),
            "epochs_run": len(rows), "train_seconds": round(float(rows[-1].get("time", 0) or 0), 1),
            "class_names": sorted(p.name for p in (config.PROCESSED_DIR / "train").iterdir() if p.is_dir())}

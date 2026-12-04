"""Stage 08 - score the trained models on the untouched TEST split and compare them.

    <venv python> "08 Model Evaluation/evaluate_models.py"

Reads 10 Outputs/models (stage 07) and 01 Data/processed/test; writes 10 Outputs/reports/.
Idempotent: a model whose weights and test set are unchanged keeps its cached metrics (including
the timing measurements, which would otherwise differ on every run); all comparison files are
rebuilt from those metrics on every run.
"""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
import sys
import time
from math import sqrt
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score

import config
import reporting
from predictors import Predictor


# --------------------------------------------------------------------------- inputs
def read_test_rows() -> list[dict]:
    splits_csv = config.PROCESSED_DIR / "splits.csv"
    if not splits_csv.exists():
        sys.exit(f"[evaluate] {splits_csv} not found. Run stages 05-07 first.")
    with splits_csv.open(newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["split"] == "test"]
    rows.sort(key=lambda r: (r["label"], r["filename"]))
    for r in rows:
        r["path"] = config.PROCESSED_DIR / "test" / r["label"] / r["filename"]
        if not r["path"].exists():
            sys.exit(f"[evaluate] test image missing: {r['path']}")
    return rows


def read_result(name: str) -> dict:
    path = config.MODELS_DIR / name / "result.json"
    if not path.exists():
        sys.exit(f"[evaluate] {path} not found. Run stage 07 (Model Training) first.")
    return json.loads(path.read_text(encoding="utf-8"))


def test_fingerprint(rows: list[dict]) -> str:
    digest = hashlib.sha256()
    for r in rows:
        digest.update(f"{r['label']}/{r['filename']}:{r['sha256']}\n".encode())
    return digest.hexdigest()


# --------------------------------------------------------------------------- metrics
def wilson_interval(correct: int, n: int, z: float = 1.96) -> list[float]:
    """95% confidence interval for an accuracy measured on n images."""
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(centre - half, 4), round(centre + half, 4)]


def median_latency_ms(predictor: Predictor, images: list[Image.Image]) -> float:
    for image in images[:config.WARMUP_IMAGES]:
        predictor.predict_one(image)
    times = []
    for image in images:
        started = time.perf_counter()
        predictor.predict_one(image)                 # includes preprocessing; the result is copied back to the CPU
        times.append((time.perf_counter() - started) * 1000)
    return round(statistics.median(times), 2)


def load_images(rows: list[dict], count: int) -> list[Image.Image]:
    step = max(1, len(rows) // count)                # spread over both classes
    images = []
    for r in rows[::step][:count]:
        with Image.open(r["path"]) as img:
            images.append(img.convert("RGB"))
    return images


def evaluate_one(name: str, result: dict, rows: list[dict], fingerprint: str) -> dict:
    out_dir = config.REPORTS_DIR / name
    metrics_path = out_dir / "metrics.json"
    signature = hashlib.sha256(f"{result['signature']}|{fingerprint}|{config.EVAL_VERSION}".encode()).hexdigest()
    if metrics_path.exists():
        cached = json.loads(metrics_path.read_text(encoding="utf-8"))
        if cached.get("signature") == signature and (out_dir / "predictions.csv").exists():
            print(f"[evaluate] {name}: unchanged since the last run - using cached metrics.")
            return cached

    print(f"[evaluate] {name}: scoring {len(rows)} test images ...", flush=True)
    gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor = Predictor(name, result, gpu)
    probs = predictor.predict_probs([r["path"] for r in rows])
    y_true = np.array([config.CLASSES.index(r["label"]) for r in rows])
    y_pred = probs.argmax(1)

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    print(f"[evaluate] {name}: timing ({gpu.type} + cpu) ...", flush=True)
    latency = {gpu.type: median_latency_ms(predictor, load_images(rows, config.LATENCY_IMAGES_GPU))}
    if gpu.type != "cpu":
        cpu_predictor = Predictor(name, result, torch.device("cpu"))
        latency["cpu"] = median_latency_ms(cpu_predictor, load_images(rows, config.LATENCY_IMAGES_CPU))
    latency = {"gpu": latency.get("cuda"), "cpu": latency["cpu"]}

    metrics = {
        "model": name, "framework": result["framework"], "signature": signature, "n_test": len(rows),
        "accuracy": round(float(accuracy), 4), "accuracy_ci95": wilson_interval(int((y_true == y_pred).sum()), len(rows)),
        "per_class": {c: {"precision": round(float(precision[i]), 4), "recall": round(float(recall[i]), 4),
                          "f1": round(float(f1[i]), 4), "support": int(support[i])} for i, c in enumerate(config.CLASSES)},
        "macro_f1": round(float(f1.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs[:, 1])), 4),
        "confusion_matrix": cm.tolist(),             # rows = true class, columns = predicted class, order = CLASSES
        "n_errors": int((y_true != y_pred).sum()),
        "parameters": int(predictor.n_params),
        "weights_mb": round(predictor.weights_path.stat().st_size / 1e6, 1),
        "latency_ms_per_image": latency,
        "val_accuracy": result["best_val_accuracy"], "best_epoch": result["best_epoch"],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "true_label", "pred_label", "p_metal", "p_plastic", "correct"])
        for r, p, t, y in zip(rows, probs, y_true, y_pred):
            writer.writerow([r["filename"], config.CLASSES[t], config.CLASSES[y], f"{p[0]:.4f}", f"{p[1]:.4f}", int(t == y)])
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    del predictor
    return metrics


def main() -> None:
    rows = read_test_rows()
    fingerprint = test_fingerprint(rows)
    results = {name: read_result(name) for name in config.MODEL_NAMES}
    print(f"[evaluate] test images: {len(rows)} "
          + ", ".join(f"{c}: {sum(r['label'] == c for r in rows)}" for c in config.CLASSES))

    all_metrics = [evaluate_one(name, results[name], rows, fingerprint) for name in config.MODEL_NAMES]
    reporting.build_reports(all_metrics, rows)


if __name__ == "__main__":
    main()

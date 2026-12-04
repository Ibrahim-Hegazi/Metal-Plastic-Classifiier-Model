"""Overfitting diagnostics: compare each model on train / val / test and plot its learning curves.

    <venv python> "08 Model Evaluation/check_overfitting.py"

Train accuracy is measured on the ORIGINAL training images only (no augmented copies), in
evaluation mode, with the same preprocessing as val/test, so the three splits are comparable.
Output: 10 Outputs/reports/overfitting_check.md and learning_curves.png (rebuilt on every run).
"""
from __future__ import annotations

import csv
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import torch                             # noqa: E402

import config                            # noqa: E402
from predictors import Predictor         # noqa: E402

COLORS = {"yolo11n-cls": "#c2410c", "resnet18": "#1d4ed8", "efficientnet_b0": "#15803d"}


def split_files(split: str) -> tuple[list, np.ndarray]:
    files, labels = [], []
    for index, label in enumerate(config.CLASSES):
        for path in sorted((config.PROCESSED_DIR / split / label).glob("*.jpg")):
            if "__aug" in path.name:               # skip augmented copies: originals only
                continue
            files.append(path)
            labels.append(index)
    return files, np.array(labels)


def score(probs: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    accuracy = float((probs.argmax(1) == labels).mean())
    log_loss = float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-7, 1)).mean())
    return accuracy, log_loss


def read_curves(name: str) -> dict:
    """Per-epoch train loss / val loss / val accuracy, from the files written by stage 07."""
    model_dir = config.MODELS_DIR / name
    if name == "yolo11n-cls":
        with (model_dir / "results.csv").open(newline="", encoding="utf-8") as handle:
            rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(handle)]
        return {"epoch": [int(float(r["epoch"])) for r in rows], "train_loss": [float(r["train/loss"]) for r in rows],
                "val_loss": [float(r["val/loss"]) for r in rows], "val_acc": [float(r["metrics/accuracy_top1"]) for r in rows]}
    with (model_dir / "metrics.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {"epoch": [int(r["epoch"]) for r in rows], "train_loss": [float(r["train_loss"]) for r in rows],
            "val_loss": [float(r["val_loss"]) for r in rows], "val_acc": [float(r["val_acc"]) for r in rows]}


def main() -> None:
    splits = {s: split_files(s) for s in ("train", "val", "test")}
    print("[overfit] images per split (originals only): " + ", ".join(f"{s}: {len(f)}" for s, (f, _) in splits.items()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows, curves = [], {}
    for name in config.MODEL_NAMES:
        result = json.loads((config.MODELS_DIR / name / "result.json").read_text(encoding="utf-8"))
        predictor = Predictor(name, result, device)
        scores = {s: score(predictor.predict_probs(files), labels) for s, (files, labels) in splits.items()}
        curve = read_curves(name)
        curves[name] = curve
        val_losses = curve["val_loss"]
        min_epoch = curve["epoch"][int(np.argmin(val_losses))]
        rows.append({"model": name, "scores": scores, "best_epoch": result["best_epoch"], "epochs_run": result["epochs_run"],
                     "min_val_loss_epoch": min_epoch, "min_val_loss": min(val_losses), "last_val_loss": val_losses[-1]})
        del predictor

    plot_curves(rows, curves)
    write_report(rows)
    for r in rows:
        s = r["scores"]
        print(f"[overfit] {r['model']:<16} acc train {s['train'][0]:.3f} | val {s['val'][0]:.3f} | test {s['test'][0]:.3f}   "
              f"loss train {s['train'][1]:.3f} | val {s['val'][1]:.3f} | test {s['test'][1]:.3f}")


def plot_curves(rows: list[dict], curves: dict) -> None:
    fig, axes = plt.subplots(1, len(rows), figsize=(4.6 * len(rows), 3.8), squeeze=False)
    for ax, r in zip(axes[0], rows):
        c = curves[r["model"]]
        color = COLORS[r["model"]]
        ax.plot(c["epoch"], c["train_loss"], color=color, lw=2, label="train loss")
        ax.plot(c["epoch"], c["val_loss"], color=color, lw=2, ls="--", label="validation loss")
        ax.axvline(r["best_epoch"], color="#666", lw=1, ls=":")
        ax.text(r["best_epoch"], ax.get_ylim()[1] * 0.97, " saved epoch", fontsize=8, color="#444", va="top")
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.set_title(r["model"], loc="left", fontsize=11)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("loss (log scale)")
    axes[0][0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "learning_curves.png", dpi=130)
    plt.close(fig)


def write_report(rows: list[dict]) -> None:
    lines = ["# Overfitting check", "",
             "Accuracy and loss per split. Train numbers use only the original training images (no augmented copies), "
             "in evaluation mode. 'Gap' = train accuracy minus test accuracy.", "",
             "| Model | Train acc | Val acc | Test acc | Gap | Train loss | Val loss | Test loss | Lowest val loss at epoch | Saved epoch | Epochs run |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        s = r["scores"]
        lines.append(f"| {r['model']} | {s['train'][0]:.1%} | {s['val'][0]:.1%} | {s['test'][0]:.1%} | "
                     f"{(s['train'][0] - s['test'][0]) * 100:.1f} pts | {s['train'][1]:.3f} | {s['val'][1]:.3f} | {s['test'][1]:.3f} | "
                     f"{r['min_val_loss_epoch']} | {r['best_epoch']} | {r['epochs_run']} |")
    (config.REPORTS_DIR / "overfitting_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if not (config.MODELS_DIR / config.MODEL_NAMES[0] / "result.json").exists():
        sys.exit("[overfit] Train the models first (stage 07).")
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    main()

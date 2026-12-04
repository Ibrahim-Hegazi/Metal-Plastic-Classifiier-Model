"""Turn per-model metrics into the comparison table, plots, hard-image list and summary."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
from PIL import Image, ImageDraw                                   # noqa: E402

import config                                                      # noqa: E402

COLORS = {"yolo11n-cls": "#c2410c", "resnet18": "#1d4ed8", "efficientnet_b0": "#15803d"}


def ranked(all_metrics: list[dict]) -> list[dict]:
    """Best first: accuracy, then macro-F1, then faster GPU/CPU inference."""
    def key(m):
        latency = m["latency_ms_per_image"]["gpu"] or m["latency_ms_per_image"]["cpu"]
        return (-m["accuracy"], -m["macro_f1"], latency)
    return sorted(all_metrics, key=key)


# --------------------------------------------------------------------------- tables
def write_comparison_csv(order: list[dict]) -> None:
    columns = ["rank", "model", "framework", "test_accuracy", "ci95_low", "ci95_high", "errors", "n_test", "macro_f1",
               "roc_auc", "metal_precision", "metal_recall", "plastic_precision", "plastic_recall", "val_accuracy",
               "parameters", "weights_mb", "latency_gpu_ms", "latency_cpu_ms"]
    with (config.REPORTS_DIR / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for rank, m in enumerate(order, 1):
            pc = m["per_class"]
            writer.writerow([rank, m["model"], m["framework"], m["accuracy"], *m["accuracy_ci95"], m["n_errors"], m["n_test"],
                             m["macro_f1"], m["roc_auc"], pc["metal"]["precision"], pc["metal"]["recall"],
                             pc["plastic"]["precision"], pc["plastic"]["recall"], m["val_accuracy"], m["parameters"],
                             m["weights_mb"], m["latency_ms_per_image"]["gpu"], m["latency_ms_per_image"]["cpu"]])


def collect_predictions(all_metrics: list[dict]) -> dict[str, dict[str, dict]]:
    """{model: {filename: row}} from each model's predictions.csv."""
    out = {}
    for m in all_metrics:
        with (config.REPORTS_DIR / m["model"] / "predictions.csv").open(newline="", encoding="utf-8") as handle:
            out[m["model"]] = {r["filename"]: r for r in csv.DictReader(handle)}
    return out


def write_misclassified_and_hard(all_metrics: list[dict], rows: list[dict]) -> list[dict]:
    predictions = collect_predictions(all_metrics)
    source = {r["filename"]: r["source"] for r in rows}
    hard = []
    for r in rows:
        wrong = [m["model"] for m in all_metrics if predictions[m["model"]][r["filename"]]["correct"] == "0"]
        if wrong:
            hard.append({"filename": r["filename"], "true_label": r["label"], "source": source[r["filename"]],
                         "n_models_wrong": len(wrong), "models_wrong": " ".join(wrong), "path": r["path"]})
    hard.sort(key=lambda h: (-h["n_models_wrong"], h["true_label"], h["filename"]))
    with (config.REPORTS_DIR / "hard_images.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "true_label", "source", "n_models_wrong", "models_wrong"])
        writer.writerows([[h["filename"], h["true_label"], h["source"], h["n_models_wrong"], h["models_wrong"]] for h in hard])
    for m in all_metrics:                                          # per-model list of its own mistakes
        with (config.REPORTS_DIR / m["model"] / "misclassified.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["filename", "true_label", "pred_label", "p_metal", "p_plastic"])
            for p in predictions[m["model"]].values():
                if p["correct"] == "0":
                    writer.writerow([p["filename"], p["true_label"], p["pred_label"], p["p_metal"], p["p_plastic"]])
    return hard


# --------------------------------------------------------------------------- plots
def plot_confusions(order: list[dict]) -> None:
    fig, axes = plt.subplots(1, len(order), figsize=(4.2 * len(order), 4.2), squeeze=False)
    for ax, m in zip(axes[0], order):
        cm = m["confusion_matrix"]
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(max(r) for r in cm) * 1.15)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i][j], ha="center", va="center", fontsize=16,
                        color="white" if cm[i][j] > max(max(r) for r in cm) / 2 else "black")
        ax.set_xticks([0, 1], config.CLASSES)
        ax.set_yticks([0, 1], config.CLASSES)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{m['model']}\naccuracy {m['accuracy']:.1%}  ({m['n_errors']} errors)", fontsize=11)
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "confusion_matrices.png", dpi=130)
    plt.close(fig)


def plot_comparison(order: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(8, 1.2 + 1.1 * len(order)))
    for y, m in enumerate(reversed(order)):
        low, high = m["accuracy_ci95"]
        c = COLORS.get(m["model"], "#444")
        ax.plot([low, high], [y, y], color=c, lw=3, alpha=0.35, solid_capstyle="round")
        ax.plot(m["accuracy"], y, "o", color=c, ms=10, label="test accuracy (bar = 95% CI)" if y == 0 else None)
        ax.plot(m["macro_f1"], y - 0.22, "D", color=c, ms=6, mfc="white", label="macro F1" if y == 0 else None)
        ax.text(high + 0.004, y, f"{m['accuracy']:.1%}", va="center", fontsize=10)
    ax.set_yticks(range(len(order)), [m["model"] for m in reversed(order)])
    ax.set_xlim(0.9, 1.0)
    ax.set_xlabel("score (axis starts at 0.90)")
    ax.set_title("Test-set comparison", loc="left", fontsize=12)
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "comparison.png", dpi=130)
    plt.close(fig)


def plot_gallery(hard: list[dict]) -> int:
    chosen = [h for h in hard if h["n_models_wrong"] >= config.GALLERY_MIN_MODELS_WRONG][:config.GALLERY_MAX_IMAGES]
    target = config.REPORTS_DIR / "misclassified_gallery.png"
    if not chosen:
        target.unlink(missing_ok=True)
        return 0
    cols, w, h_img, cap = 4, 260, 200, 34
    rows_n = (len(chosen) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows_n * (h_img + cap)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, item in enumerate(chosen):
        x, y = (k % cols) * w, (k // cols) * (h_img + cap)
        with Image.open(item["path"]) as img:
            thumb = img.convert("RGB")
        thumb.thumbnail((w - 6, h_img))
        sheet.paste(thumb, (x + 3, y + cap))
        draw.text((x + 4, y + 2), f"true: {item['true_label']}   wrong in {item['n_models_wrong']} models", fill="black")
        draw.text((x + 4, y + 16), item["filename"][:38], fill="#555555")
    sheet.save(target)
    return len(chosen)


# --------------------------------------------------------------------------- summary
def write_summary(order: list[dict], hard: list[dict], gallery_count: int) -> None:
    best = order[0]
    n = best["n_test"]
    lines = ["# Model comparison (test split)", "",
             f"Scored on {n} images that were never used for training, augmentation or choosing epochs.", "",
             "| Rank | Model | Accuracy (95% CI) | Errors | Macro F1 | ROC AUC | Params | Size | GPU ms/img | CPU ms/img |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for rank, m in enumerate(order, 1):
        lo, hi = m["accuracy_ci95"]
        lat = m["latency_ms_per_image"]
        lines.append(f"| {rank} | {m['model']} | {m['accuracy']:.1%} ({lo:.1%}-{hi:.1%}) | {m['n_errors']} | {m['macro_f1']:.3f} | "
                     f"{m['roc_auc']:.3f} | {m['parameters'] / 1e6:.2f} M | {m['weights_mb']} MB | {lat['gpu']} | {lat['cpu']} |")
    lines += ["", "Per-class results (precision / recall):", "",
              "| Model | Metal | Plastic |", "|---|---|---|"]
    for m in order:
        pc = m["per_class"]
        lines.append(f"| {m['model']} | {pc['metal']['precision']:.3f} / {pc['metal']['recall']:.3f} | "
                     f"{pc['plastic']['precision']:.3f} / {pc['plastic']['recall']:.3f} |")

    runner_up = order[1] if len(order) > 1 else None
    lines += ["", "## Reading the numbers", "",
              f"- Highest test accuracy: **{best['model']}** ({best['accuracy']:.1%}, {best['n_errors']} of {n} wrong)."]
    if runner_up:
        overlap = runner_up["accuracy_ci95"][1] >= best["accuracy_ci95"][0]
        lines.append("- The confidence intervals of the top models overlap, so with a test set this size the ranking between "
                     "them is **not statistically conclusive**; treat close models as equivalent and decide on size and speed."
                     if overlap else "- The best model's interval does not overlap the runner-up's: the lead is meaningful.")
    lines += [f"- Selecting the best model by test accuracy makes its score slightly optimistic; the other columns (size, speed) "
              f"are better tie-breakers when accuracy is close.",
              f"- Images missed by two or more models ({sum(h['n_models_wrong'] >= 2 for h in hard)}) are listed in "
              f"`hard_images.csv`" + (f" and shown in `misclassified_gallery.png` ({gallery_count} shown): worth checking for wrong labels."
                                      if gallery_count else ".")]
    (config.REPORTS_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (config.REPORTS_DIR / "best_model.json").write_text(json.dumps(
        {"model": best["model"], "test_accuracy": best["accuracy"], "framework": best["framework"],
         "rule": "highest test accuracy, then macro F1, then speed"}, indent=2), encoding="utf-8")


def build_reports(all_metrics: list[dict], rows: list[dict]) -> None:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    order = ranked(all_metrics)
    write_comparison_csv(order)
    hard = write_misclassified_and_hard(all_metrics, rows)
    plot_confusions(order)
    plot_comparison(order)
    gallery_count = plot_gallery(hard)
    write_summary(order, hard, gallery_count)

    print(f"\n[evaluate] {'rank':<5}{'model':<18}{'accuracy':>9}{'errors':>8}{'macro F1':>10}{'AUC':>7}{'GPU ms':>8}{'CPU ms':>8}{'size MB':>9}")
    for rank, m in enumerate(order, 1):
        lat = m["latency_ms_per_image"]
        print(f"[evaluate] {rank:<5}{m['model']:<18}{m['accuracy']:>9.2%}{m['n_errors']:>8}{m['macro_f1']:>10.4f}"
              f"{m['roc_auc']:>7.3f}{lat['gpu']:>8}{lat['cpu']:>8}{m['weights_mb']:>9}")
    print(f"[evaluate] best model: {order[0]['model']}   reports: {config.REPORTS_DIR}")

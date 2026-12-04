"""Training loop for the torchvision models (ResNet18, EfficientNet-B0).

Fine-tunes the whole network from ImageNet weights, with mixed precision on GPU, AdamW + cosine
decay, early stopping on validation accuracy, and a checkpoint after every epoch so an
interrupted run resumes where it stopped.
"""
from __future__ import annotations

import csv
import os
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models
from torchvision import transforms as T

import config

METRIC_COLUMNS = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "seconds"]


def train_transform() -> T.Compose:
    normalize = [T.ToTensor(), T.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)]
    if not config.ONLINE_AUGMENTATION:                 # recipe v1: only a flip on top of the offline copies
        return T.Compose([T.Resize(config.IMAGE_SIZE), T.CenterCrop(config.IMAGE_SIZE), T.RandomHorizontalFlip(), *normalize])
    # Recipe v2: the offline copies from stage 06 are fixed files the net can memorise, so every epoch
    # also draws a fresh random crop, flip and mild colour change (hue stays tiny: colour matters).
    return T.Compose([T.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
                      T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.15, 0.02), *normalize])


def eval_transform() -> T.Compose:
    """Also used by stages 08/09: shorter side -> 224, centre crop 224, ImageNet normalisation."""
    return T.Compose([T.Resize(config.IMAGE_SIZE), T.CenterCrop(config.IMAGE_SIZE),
                      T.ToTensor(), T.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)])


def build_model(spec: config.ModelSpec, weights_file: Path, num_classes: int) -> nn.Module:
    net = getattr(models, spec.builder)(weights=None)
    net.load_state_dict(torch.load(weights_file, map_location="cpu", weights_only=True))   # ImageNet weights
    if spec.name == "resnet18":
        # Dropout + Linear. Stage 08 (predictors.py) rebuilds exactly this head from "head_dropout" in best.pt.
        net.fc = nn.Sequential(nn.Dropout(config.HEAD_DROPOUT), nn.Linear(net.fc.in_features, num_classes))
    else:                                                                                  # efficientnet_b0
        net.classifier[0] = nn.Dropout(config.HEAD_DROPOUT, inplace=True)                  # was 0.2
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, num_classes)
    return net


def _save(obj: dict, path: Path) -> None:
    partial = path.with_name(path.name + ".tmp")
    torch.save(obj, partial)
    os.replace(partial, path)


def _run_epoch(net, loader, device, criterion, optimizer=None, scaler=None) -> tuple[float, float]:
    training = optimizer is not None
    net.train(training)
    loss_sum, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                outputs = net(images)
                loss = criterion(outputs, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            loss_sum += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            seen += labels.size(0)
    return loss_sum / seen, correct / seen


def train(spec: config.ModelSpec, weights_file: Path, model_dir: Path, epochs: int, device: torch.device,
          signature: str, stop_after_epoch: int | None = None) -> dict:
    torch.manual_seed(config.SEED)
    torch.backends.cudnn.benchmark = False
    model_dir.mkdir(parents=True, exist_ok=True)

    train_set = datasets.ImageFolder(config.PROCESSED_DIR / "train", train_transform())
    val_set = datasets.ImageFolder(config.PROCESSED_DIR / "val", eval_transform())
    class_names = train_set.classes
    generator = torch.Generator().manual_seed(config.SEED)
    loader_args = dict(batch_size=config.BATCH_SIZE, num_workers=config.WORKERS, pin_memory=device.type == "cuda",
                       persistent_workers=config.WORKERS > 0)
    train_loader = DataLoader(train_set, shuffle=True, generator=generator, drop_last=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)

    net = build_model(spec, weights_file, len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)    # training only
    eval_criterion = nn.CrossEntropyLoss()                                      # plain loss on val, comparable across recipes
    optimizer = torch.optim.AdamW(net.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history: list[dict] = []
    best = {"acc": -1.0, "loss": float("inf"), "epoch": 0}
    bad_epochs, start_epoch, elapsed_before = 0, 1, 0.0

    last_path = model_dir / "last.pt"
    if last_path.exists():                                         # resume an interrupted run
        ckpt = torch.load(last_path, map_location="cpu", weights_only=True)
        if ckpt.get("signature") == signature:
            net.load_state_dict(ckpt["state_dict"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            scaler.load_state_dict(ckpt["scaler"])
            history, best, bad_epochs = ckpt["history"], ckpt["best"], ckpt["bad_epochs"]
            start_epoch = ckpt["epoch"] + 1
            elapsed_before = sum(row["seconds"] for row in history)
            print(f"[{spec.name}] resuming after epoch {ckpt['epoch']}", flush=True)

    for epoch in range(start_epoch, epochs + 1):
        started = time.time()
        train_loss, train_acc = _run_epoch(net, train_loader, device, criterion, optimizer, scaler)
        val_loss, val_acc = _run_epoch(net, val_loader, device, eval_criterion)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        row = {"epoch": epoch, "train_loss": round(train_loss, 5), "train_acc": round(train_acc, 5),
               "val_loss": round(val_loss, 5), "val_acc": round(val_acc, 5), "lr": f"{lr:.6g}",
               "seconds": round(time.time() - started, 1)}
        history.append(row)

        # The saved epoch is the one with the lowest validation LOSS (ties: higher accuracy). Loss is a
        # smoother signal than accuracy on a 245-image validation set, where one image moves accuracy 0.4 pts.
        improved = (val_loss, -val_acc) < (best["loss"], -best["acc"])
        if improved:
            best = {"acc": val_acc, "loss": val_loss, "epoch": epoch}
            bad_epochs = 0
            _save({"model": spec.name, "state_dict": net.state_dict(), "class_names": class_names,
                   "image_size": config.IMAGE_SIZE, "val_acc": val_acc, "epoch": epoch,
                   "head_dropout": config.HEAD_DROPOUT}, model_dir / "best.pt")
        else:
            bad_epochs += 1

        _save({"signature": signature, "epoch": epoch, "state_dict": net.state_dict(), "optimizer": optimizer.state_dict(),
               "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "history": history,
               "best": best, "bad_epochs": bad_epochs}, last_path)
        with (model_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=METRIC_COLUMNS)
            writer.writeheader()
            writer.writerows(history)

        print(f"[{spec.name}] epoch {epoch:>2}/{epochs}  train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f} | lr {lr:.2e} | {row['seconds']}s"
              + ("  *best*" if improved else ""), flush=True)

        if stop_after_epoch is not None and epoch >= stop_after_epoch:
            raise SystemExit(f"[{spec.name}] stopped after epoch {epoch} (--stop-after-epoch, test only)")
        if bad_epochs >= config.PATIENCE:
            print(f"[{spec.name}] early stopping: no improvement for {config.PATIENCE} epochs", flush=True)
            break

    return {"best_weights": "best.pt", "last_weights": "last.pt", "best_val_accuracy": best["acc"],
            "best_epoch": best["epoch"], "epochs_run": len(history), "train_seconds": round(elapsed_before + sum(
                row["seconds"] for row in history[start_epoch - 1:]), 1), "class_names": class_names}

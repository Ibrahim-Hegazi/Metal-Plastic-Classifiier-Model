"""Load a trained model from stage 07 and expose one uniform prediction interface.

Probabilities always come back as an array of shape (n_images, 2) in config.CLASSES order
(metal, plastic), whatever the framework.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

import config


def _nms_cpu_fallback() -> None:
    """The project's torchvision is the CPU-only build (see 02 Environment Setup), which has no CUDA
    kernel for nms; Ultralytics calls it once while warming up a model, so run that call on the CPU."""
    import torchvision

    original = torchvision.ops.nms
    if getattr(original, "_cpu_fallback", False):
        return

    def nms(boxes, scores, iou_threshold):
        if boxes.is_cuda:
            return original(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)
        return original(boxes, scores, iou_threshold)

    nms._cpu_fallback = True
    torchvision.ops.nms = nms


class Predictor:
    def __init__(self, name: str, result: dict, device: torch.device):
        self.name, self.device = name, device
        self.framework = result["framework"]
        weights = config.MODELS_DIR / name / result["best_weights"]
        self.weights_path = weights
        if self.framework == "ultralytics":
            self._load_yolo(weights)
        else:
            self._load_torchvision(weights)

    # ------------------------------------------------------------------ loading
    def _load_torchvision(self, weights: Path) -> None:
        from torchvision import models
        from torchvision import transforms as T

        ckpt = torch.load(weights, map_location="cpu", weights_only=True)
        if tuple(ckpt["class_names"]) != config.CLASSES:
            raise ValueError(f"{self.name}: class order {ckpt['class_names']} != {config.CLASSES}")
        net = getattr(models, self.name)(weights=None)
        dropout = ckpt.get("head_dropout", 0.0)            # 0.0 for models trained with the v1 recipe
        if self.name == "resnet18":
            linear = nn.Linear(net.fc.in_features, len(config.CLASSES))
            net.fc = nn.Sequential(nn.Dropout(dropout), linear) if dropout > 0 else linear
        else:
            net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, len(config.CLASSES))
        net.load_state_dict(ckpt["state_dict"])
        self.net = net.eval().to(self.device)
        self.n_params = sum(p.numel() for p in net.parameters())
        # identical to the evaluation transform used in training
        self.transform = T.Compose([T.Resize(config.IMAGE_SIZE), T.CenterCrop(config.IMAGE_SIZE), T.ToTensor(),
                                    T.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)])

    def _load_yolo(self, weights: Path) -> None:
        import os

        os.environ["YOLO_CONFIG_DIR"] = str(config.ULTRALYTICS_DIR / "config")   # before the first import
        (config.ULTRALYTICS_DIR / "config").mkdir(parents=True, exist_ok=True)
        from ultralytics import YOLO, settings

        settings.update({"sync": False, "runs_dir": str(config.ULTRALYTICS_DIR / "runs"),
                         "datasets_dir": str(config.ULTRALYTICS_DIR / "datasets"),
                         "weights_dir": str(config.ULTRALYTICS_DIR / "weights")})
        _nms_cpu_fallback()
        self.yolo = YOLO(str(weights))
        names = self.yolo.names                       # {0: 'metal', 1: 'plastic'}
        self._yolo_order = [next(i for i, n in names.items() if n == c) for c in config.CLASSES]
        self._yolo_device = 0 if self.device.type == "cuda" else "cpu"
        self.n_params = sum(p.numel() for p in self.yolo.model.parameters())

    # ------------------------------------------------------------------ prediction
    def predict_probs(self, paths: list[Path]) -> np.ndarray:
        """Probabilities for many image files (batched)."""
        if self.framework == "ultralytics":
            results = self.yolo.predict([str(p) for p in paths], imgsz=config.IMAGE_SIZE, batch=config.BATCH_SIZE,
                                        stream=True, verbose=False, device=self._yolo_device)
            return np.stack([r.probs.data.cpu().numpy()[self._yolo_order] for r in results])
        out = []
        for start in range(0, len(paths), config.BATCH_SIZE):
            batch = []
            for p in paths[start:start + config.BATCH_SIZE]:
                with Image.open(p) as img:
                    batch.append(self.transform(img.convert("RGB")))
            with torch.inference_mode():
                out.append(self.net(torch.stack(batch).to(self.device)).softmax(1).cpu().numpy())
        return np.concatenate(out)

    def predict_one(self, image: Image.Image) -> np.ndarray:
        """Probabilities for a single decoded image (used for latency timing: includes preprocessing)."""
        if self.framework == "ultralytics":
            result = self.yolo.predict(image, imgsz=config.IMAGE_SIZE, verbose=False, device=self._yolo_device)[0]
            return result.probs.data.cpu().numpy()[self._yolo_order]
        with torch.inference_mode():
            return self.net(self.transform(image).unsqueeze(0).to(self.device)).softmax(1).cpu().numpy()[0]

"""Model inference without any web code: load the three trained models once, classify one image, vote.

The web app uses this today; the later "watch a folder for new camera images" script can import the same
`InferenceService` and call `classify(image)` unchanged.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from collections import Counter

import numpy as np
import torch
from PIL import Image, ImageOps

import app_config

# Reuse stage 08's model loader (and its config) instead of copying it.
sys.path.insert(0, str(app_config.EVALUATION_DIR))
import config as eval_config      # noqa: E402  (stage 08 config; resolves to 08 Model Evaluation/config.py)
from predictors import Predictor  # noqa: E402


class ModelsNotReady(RuntimeError):
    """Stage 07 has not produced the trained models yet."""


class InferenceService:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes = eval_config.CLASSES
        self.predictors: list[Predictor] = []
        self._lock = threading.Lock()          # the models are shared objects: one image at a time

    # ------------------------------------------------------------------ start-up
    def load(self) -> None:
        for name in eval_config.MODEL_NAMES:
            result_path = app_config.MODELS_DIR / name / "result.json"
            if not result_path.exists():
                raise ModelsNotReady(f"Trained model '{name}' not found. Run stages 07 first: run_pipeline.bat 07")
            result = json.loads(result_path.read_text(encoding="utf-8"))
            self.predictors.append(Predictor(name, result, self.device))
        warm_up = Image.new("RGB", (eval_config.IMAGE_SIZE, eval_config.IMAGE_SIZE), (128, 128, 128))
        for predictor in self.predictors:      # first call of each model is slow (kernels, caches): do it now
            predictor.predict_one(warm_up)

    # ------------------------------------------------------------------ prediction
    def classify(self, image: Image.Image) -> dict:
        """Run all models on one image and return each model's answer plus the majority vote."""
        image = ImageOps.exif_transpose(image).convert("RGB")      # phone/camera photos carry a rotation flag
        per_model = []
        with self._lock:
            for predictor in self.predictors:
                start = time.perf_counter()
                probs = np.asarray(predictor.predict_one(image), dtype=float)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - start) * 1000
                best = int(probs.argmax())
                per_model.append({
                    "model": app_config.MODEL_DISPLAY_NAMES.get(predictor.name, predictor.name),
                    "label": self.classes[best],
                    "confidence": float(probs[best]),
                    "probabilities": {c: float(p) for c, p in zip(self.classes, probs)},
                    "time_ms": round(elapsed_ms, 1),
                })
        return {"models": per_model, "vote": self._vote(per_model), "device": self.device.type}

    def _vote(self, per_model: list[dict]) -> dict:
        votes = Counter(m["label"] for m in per_model)
        top = max(votes.values())
        leaders = [label for label, n in votes.items() if n == top]
        # A tie cannot happen with 3 models and 2 classes, but stay correct if models are added later:
        # break it by the average probability each tied label received.
        winner = max(leaders, key=lambda label: np.mean([m["probabilities"][label] for m in per_model]))
        avg_conf = float(np.mean([m["probabilities"][winner] for m in per_model]))
        unanimous = votes[winner] == len(per_model)
        return {
            "label": winner,
            "votes": {label: votes.get(label, 0) for label in self.classes},
            "agreeing_models": votes[winner],
            "total_models": len(per_model),
            "average_confidence": avg_conf,
            "uncertain": (not unanimous) or avg_conf < app_config.UNCERTAIN_BELOW,
        }

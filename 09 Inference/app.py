"""Local web demo: upload an image, get each model's label and the majority vote, plus environmental advice.

Start it with:  run_pipeline.bat 09        then open  http://127.0.0.1:8000
"""
from __future__ import annotations

import io
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("PYTHONUTF8", "1")

import uvicorn                                       # noqa: E402
from fastapi import FastAPI, File, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse           # noqa: E402
from fastapi.staticfiles import StaticFiles          # noqa: E402
from PIL import Image, UnidentifiedImageError        # noqa: E402

import app_config                                    # noqa: E402
from inference_service import InferenceService       # noqa: E402
from suggestions import UNCERTAIN_NOTE, advice_for   # noqa: E402

service = InferenceService()


@asynccontextmanager
async def lifespan(_: FastAPI):
    print("Loading the three trained models ...", flush=True)
    service.load()
    print(f"Ready on {service.device.type.upper()}. Open http://{app_config.HOST}:{app_config.PORT}", flush=True)
    yield


app = FastAPI(title="Metal vs Plastic classifier", lifespan=lifespan,
              docs_url=None, redoc_url=None, openapi_url=None)       # no public API docs needed for a local demo
app.mount("/static", StaticFiles(directory=app_config.STATIC_DIR), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(app_config.STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "device": service.device.type,
            "models": [app_config.MODEL_DISPLAY_NAMES.get(p.name, p.name) for p in service.predictors]}


@app.post("/api/predict")
def predict(file: UploadFile = File(...)) -> dict:
    # A plain `def` endpoint: FastAPI runs it in a worker thread, so the page's loading animation keeps moving.
    if file.content_type not in app_config.ALLOWED_CONTENT_TYPES:
        raise HTTPException(415, "Please upload a JPG, PNG, WEBP or BMP image.")
    limit = app_config.MAX_UPLOAD_MB * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"The image is larger than {app_config.MAX_UPLOAD_MB} MB.")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()                          # decode now, so a corrupt file fails here with a clear message
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(400, "That file could not be read as an image.")
    result = service.classify(image)

    label = result["vote"]["label"]
    result["advice"] = advice_for(label)
    result["uncertain_note"] = UNCERTAIN_NOTE if result["vote"]["uncertain"] else None
    return result


if __name__ == "__main__":
    uvicorn.run(app, host=app_config.HOST, port=app_config.PORT, log_level="warning")

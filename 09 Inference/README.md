# 09 Inference

**Purpose:** a small local website to try the trained models: upload an image, see each model's label, the majority vote, and an environmental tip for the winning label.

- **Input:** the three trained models in `10 Outputs/models/` (stage 07) and an image you upload in the browser.
- **Output:** the answer on the page. Nothing is saved: the uploaded image lives only in memory for the request.

**Run:**

```powershell
.\run_pipeline.bat 09
```

Wait for `Ready on CUDA` (or `CPU`), then open **http://127.0.0.1:8000**. Press `Ctrl+C` in the terminal to stop. Stage 09 is left out of the plain `run_pipeline.bat` (run everything) because a server never finishes.

Files:

| File | Role |
|---|---|
| `app.py` | FastAPI app: serves the page, `GET /api/health`, `POST /api/predict` (image in, JSON out); checks type, size and that the file really is an image |
| `inference_service.py` | Loads the three models once (reusing stage 08's loader), runs one image through all of them, takes the vote. No web code, so the later folder-watching script can reuse it as it is |
| `suggestions.py` | The environmental advice per label, and the "not sure" note |
| `app_config.py` | Host/port, upload limits, uncertainty threshold, display names |
| `static/` | `index.html`, `style.css`, `app.js`: upload box, loading screen, result cards |

**How the answer is built**
- Every model gives a probability for metal and for plastic; its label is the larger one.
- The final label is the **majority vote** of the three models (with 3 models and 2 classes there can be no tie). The advice at the bottom of the page follows this label.
- The result is flagged **"not sure"** (a yellow note is added; the advice still follows the vote) when the models do not all agree, or when their average probability for the winning label is below 70% (`UNCERTAIN_BELOW`).
- Preprocessing is the same as in training and evaluation. Checked: for two test images the page returns the same probabilities as stage 08's `predictions.csv` (to 3-4 decimals).
- The loading screen stays visible at least 0.7 s so it does not flash; the three models are ticked off when the server answers (it answers for all three at once).

**Safety**
- The server listens on `127.0.0.1` only, so other computers cannot reach it.
- Uploads: JPG/PNG/WEBP/BMP only, max 10 MB, decoded with Pillow before use; the API documentation pages are switched off.
- The page builds all text with `textContent`, so nothing from the server can inject HTML.

**Limits to know**
- The models learned from clean, single-item photos (TrashNet and Kaggle). Cluttered or differently lit camera images can score lower than the 94-97% test accuracy. Treat the "not sure" flag seriously.
- The environmental tips are general; local recycling rules differ.

**Next (not built yet):** a script that watches an input folder for new camera images and classifies each one with the same `InferenceService`.

**Status:** implemented and tested (API calls, error cases, loading screen and results in the browser).

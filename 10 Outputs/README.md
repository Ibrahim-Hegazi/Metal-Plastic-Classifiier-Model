# 10 Outputs

**Purpose:** everything the pipeline produces that is not data: trained models, logs, plots and reports. No code lives here.

| Subfolder | Written by | Content |
|---|---|---|
| `models/` | 07 Model Training | per model: best and last weights, per-epoch metrics, `result.json` |
| `reports/` | 08 Model Evaluation | `summary.md`, comparison table and plots, confusion matrices, overfitting check, hard images, `best_model.json` |
| `_ultralytics_scratch/` | 07 / 08 / 09 | Ultralytics' own settings and scratch files, kept inside the project on purpose |

Stage 09 (the web demo) saves nothing here: uploaded images stay in memory only.

The whole folder is git-ignored and can be rebuilt by re-running the pipeline.

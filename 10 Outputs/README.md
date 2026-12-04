# 10 Outputs

**Purpose:** everything the pipeline produces that is not data: trained models, logs, plots and reports. No code lives here.

| Subfolder | Written by | Content |
|---|---|---|
| `models/` | 07 Model Training | weights, training curves, configs per model |
| `reports/` | 08 Model Evaluation | metrics, comparison table, confusion matrices |
| `predictions/` | 09 Inference | prediction CSVs for new images |

The whole folder is git-ignored and can be rebuilt by re-running the pipeline.

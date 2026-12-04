# Metal vs Plastic: waste image classification

An end-to-end, rerunnable pipeline that teaches a computer to tell **metal** from **plastic** in photos of waste, as a first step toward automatic recycling sorting. It prepares the data, trains and fairly compares three deep-learning models, and includes a small local website where you upload a photo and get the answer plus an environmental tip.

![Pipeline](00%20Documents/images/pipeline.png)

## Results

Measured on 245 test photos that were never used for training or for choosing settings:

| Rank | Model | Test accuracy (95% CI) | Errors | Size | Speed on GPU / CPU |
|---|---|---|---|---|---|
| 1 | EfficientNet-B0 | **97.1%** (94.2 to 98.6) | 7 | 16.3 MB | 14.1 / 22.5 ms |
| 2 | ResNet18 | 95.1% (91.6 to 97.2) | 12 | 44.8 MB | 5.3 / 22.5 ms |
| 3 | YOLO11n-cls | 94.3% (90.6 to 96.6) | 14 | 3.2 MB | 7.2 / 8.9 ms |

The confidence intervals overlap, so the ranking is indicative, not conclusive. Most errors are plastic photos predicted as metal, typically shiny, metallised packaging that genuinely looks like metal, plus a few doubtful labels. **These numbers describe clean dataset photos; accuracy on a real camera has not been measured yet.**

![Web demo](00%20Documents/images/web_demo.jpg)

## Quick start (Windows 10/11)

1. Clone this repository and open the folder in Visual Studio Code.
2. Download the two datasets (see [Datasets](#datasets)) and put the zip files, **named exactly** as below and **not unzipped**, into `01 Data/`:
   - `hugging-face-dataset.zip`
   - `kaggle-dataset.zip`
3. Open a PowerShell terminal at the repository root and run everything:

   ```powershell
   .\run_pipeline.bat
   ```

   The first run takes about 10 minutes for the environment (mostly downloads) plus about 15 minutes for the data work and training on a GPU laptop. If it stops, fix the cause and run the same command again: finished work is skipped.
4. Read the results in `10 Outputs/reports/` (start with `summary.md`).
5. Start the web demo and open http://127.0.0.1:8000:

   ```powershell
   .\run_pipeline.bat 09
   ```

Python 3.12.3 is installed for you if it is missing; no administrator rights are needed. Stage 09 is not part of the plain command because a server keeps running until you press Ctrl+C.

## Requirements

- Windows 10/11, 64-bit, internet access for the first run, about 7 GB of free disk space.
- An NVIDIA GPU is optional. Without one, everything works but training takes hours instead of minutes.
- The setup is Windows-only (it uses PowerShell). The Python code itself is portable.

## How it works

| Stage | Folder | What it does |
|---|---|---|
| 02 | `02 Environment Setup` | Installs Python 3.12.3 if needed, creates a virtual environment, installs pinned packages, downloads pretrained weights |
| 03 | `03 Data Extraction` | Extracts only the metal and plastic images from the zips (2526 images) |
| 04 | `04 Dataset Curation` | Validates images, removes exact and near duplicates and label conflicts (1633 kept) |
| 05 | `05 Data Splitting` | Stratified 70 / 15 / 15 split into train, validation and test, with no overlap |
| 06 | `06 Data Augmentation` | Adds augmented copies to the training split only (1143 to 3642 images) |
| 07 | `07 Model Training` | Fine-tunes YOLO11n-cls, ResNet18 and EfficientNet-B0 under identical conditions |
| 08 | `08 Model Evaluation` | Scores the models on the test split; metrics, confusion matrices, overfitting check |
| 09 | `09 Inference` | Local web demo (FastAPI + HTML/JS): each model's label, a majority vote, environmental advice |

Supporting folders: `00 Documents` (documentation), `01 Data` (your zips and generated data), `10 Outputs` (trained models and reports). Every folder has its own short README.

**Idempotent by design.** Every stage fingerprints its inputs and settings, builds results in a temporary folder and swaps them in only when complete, so you can interrupt and rerun at any time. Seeds are fixed, so the data stages reproduce identical files.

## Running part of the pipeline

```powershell
.\run_pipeline.bat 05 06 07 08    # only these stages, always in pipeline order
```

To start from scratch without reinstalling libraries, delete `01 Data/raw`, `01 Data/curated`, `01 Data/processed`, `10 Outputs/models` and `10 Outputs/reports`, then run `.\run_pipeline.bat 03 04 05 06 07 08`. Never delete the two zips in `01 Data`. Details are in the User Guide.

## The web demo

Upload a JPG, PNG, WEBP or BMP (up to 10 MB). The page shows each model's label, confidence and speed, the **majority vote** as the final answer, and an environmental recommendation for the winning label. If the models disagree or are not confident, it says it is not sure instead of pretending. The server listens on `127.0.0.1` only; uploaded images are kept in memory and never saved or sent anywhere.

## Documentation

All documents are in [`00 Documents`](00%20Documents/), as PDF and Word:

| Document | For |
|---|---|
| `01 Terminology Guide` | Words and numbers a presenting student must know |
| `02 Presentation Script` | A 20-minute talk and likely questions with answers |
| `03 User Guide` | Every folder and file, and how to run everything |
| `04 Project Documentation` | The full academic report for the university |

## Datasets

The datasets are not included in this repository. Download them yourself and check their licences:

- **TrashNet** (Yang and Thung, 2016), the Hugging Face copy, as `hugging-face-dataset.zip`. Source: https://github.com/garythung/trashnet
- **Kaggle "Garbage Classification"** (12 classes), as `kaggle-dataset.zip`. [Add the exact dataset page URL, author and licence here.]

Only the `metal` and `plastic` classes are used; everything else in the archives is ignored.

## Limitations

- Clean dataset photos are not real camera images: expect lower accuracy until tested on the actual camera.
- The test set is small (245 images), so intervals are wide.
- The split is by image, not by physical object.
- Two classes only: glass or paper photos will be forced into metal or plastic.
- Windows only; CPU-only computers train slowly.

## Roadmap

A folder watcher that classifies camera images as they appear in a folder (reusing `09 Inference/inference_service.py`), a real-camera test set, a review of ambiguous labels, and more material classes.

## Safety and privacy

Installs per user without administrator rights, checks the Python installer's signature, pins package versions and never disables Windows Smart App Control. One residual risk: the YOLO starting weights come from the official Ultralytics release and are not hash-verified. The demo makes no network calls.

## Licence and credits

[Choose a licence for this repository and state it here.] Third-party components keep their own licences: PyTorch, torchvision, FastAPI, scikit-learn and others (permissive), and Ultralytics (AGPL-3.0 or a commercial licence), which matters if you redistribute or deploy the code. Model architectures: ResNet (He et al., 2016), EfficientNet (Tan and Le, 2019), YOLO11 (Ultralytics).

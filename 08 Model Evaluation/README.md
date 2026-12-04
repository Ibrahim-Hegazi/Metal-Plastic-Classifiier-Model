# 08 Model Evaluation

**Purpose:** score all trained models on the held-out **test split** and compare them fairly.

- **Input:** `10 Outputs/models/` (stage 07) and `01 Data/processed/test/`. The test images were never used for training, augmentation or choosing epochs.
- **Output:** `10 Outputs/reports/`:
  - `summary.md`: the comparison table and how to read it
  - `comparison.csv`, `comparison.png`: ranked metrics, accuracy with 95% confidence interval
  - `confusion_matrices.png`: one matrix per model
  - `hard_images.csv`, `misclassified_gallery.png`: images that two or more models get wrong
  - `best_model.json`: the winner (stage 09 uses it by default)
  - `<model>/`: `metrics.json`, `predictions.csv` (every test image with probabilities), `misclassified.csv`

**Run:**

```powershell
.\run_pipeline.bat 08
```

Files: `config.py`, `predictors.py` (loads any model behind one interface), `evaluate_models.py` (metrics + timing), `reporting.py` (tables, plots, summary).

**Metrics:** accuracy with a 95% (Wilson) confidence interval, precision / recall / F1 per class, macro F1, ROC AUC, confusion matrix, parameter count, weights file size, and inference time per image (batch size 1, GPU and CPU, including preprocessing). The best model is chosen by test accuracy, then macro F1, then speed.

**Check of the evaluation code:** running it on the validation split reproduces the validation accuracies recorded during training exactly (97.96 / 98.37 / 99.59%), so the preprocessing matches training.

**Idempotent:** a model whose weights and test set are unchanged keeps its cached metrics (timings included, since they would differ on every run); all comparison files are rebuilt from the cache, and a rerun leaves them byte-identical.

**Result on the current data (245 test images):**

| Rank | Model | Test accuracy (95% CI) | Errors | Size | GPU / CPU ms per image |
|---|---|---|---|---|---|
| 1 | EfficientNet-B0 | 97.1% (94.2-98.6%) | 7 | 16.3 MB | 14.1 / 22.5 |
| 2 | ResNet18 | 95.1% (91.6-97.2%) | 12 | 44.8 MB | 5.3 / 22.5 |
| 3 | YOLO11n-cls | 94.3% (90.6-96.6%) | 14 | 3.2 MB | 7.2 / 8.9 |

(Recipe v2, see `07 Model Training`. The first recipe scored 97.1 / 94.7 / 93.9%; the difference is 0-2 images per model, i.e. noise. Timings vary a little from run to run; the accuracies are reproducible.)

**What the results say**
- Test scores are 2-4 points below validation. Part of that is normal (the best epoch was picked on validation) and 245 images is a small set, so the confidence intervals overlap and the ranking is not conclusive.
- ResNet18 and YOLO call 11 plastic items "metal" but almost never the reverse; EfficientNet-B0 is much more balanced (1 and 6 errors).
- 18 of the 21 images that any model gets wrong are labelled plastic in the Kaggle set. Looking at `misclassified_gallery.png`: most are shiny, metallised plastic packaging (snack wrappers, a foil-like pouch) that genuinely looks like metal, plus a black tub and a wipes container; one crumpled silver sheet labelled plastic resembles aluminium foil and may be mislabelled; and one image labelled metal (a close-up of blue cans filling the frame) is called plastic by all three models, a real model error. 5 images are missed by all three models, up from 2 before regularisation: the remaining errors are shared by every model, which points at the data (hard visual cases and some label noise) rather than at any one model.

**Overfitting check** (`check_overfitting.py`, writes `overfitting_check.md` and `learning_curves.png`): compares accuracy and loss on train (original images only), validation and test, and plots the learning curves.

| Model | Train acc | Val acc | Test acc | Gap train-test | Train / val / test loss |
|---|---|---|---|---|---|
| YOLO11n-cls | 99.8% | 98.4% | 94.3% | 5.5 pts | 0.009 / 0.044 / 0.150 |
| ResNet18 | 100.0% | 99.6% | 95.1% | 4.9 pts | 0.051 / 0.076 / 0.157 |
| EfficientNet-B0 | 99.8% | 99.2% | 97.1% | 2.7 pts | 0.053 / 0.079 / 0.113 |

(Recipe v2. Recipe v1 had gaps of 5.9 / 5.3 / 2.8 points and train losses of 0.007 / 0.000 / 0.002.) The models still fit the training images almost perfectly, so there is **mild overfitting**; the regularisation changed it only slightly: accuracy was kept or improved by 0-2 images, the torchvision models are no longer 100% certain on training images (train loss 0.05 instead of 0.00, partly the label smoothing), and test errors are now more often shared by all three models. The train-test accuracy gap did not shrink much because a good part of it is not overfitting: it is images whose labels look wrong or ambiguous (see above), which no regularisation can fix. The loss values of v1 and v2 are not directly comparable (label smoothing caps the confidence on correct answers). The random split is by image, not by physical object, so several photos of the same item can sit in different splits, which would make val and test look better than a truly new object would.

**Status:** implemented and tested.

# Model Evaluation Report — Stage 3 vs E3 v1

All metrics below are reproduced directly from the saved `.joblib` bundles, [stage3_features.csv](../experiments/stage3_marksheet_model/features/stage3_features.csv), and Stage 3 evaluation outputs.

> **Score & Scope Note:** Stage 3 probability scores (`P(y=1 | x)`, reported as `risk_score_pct`) are **uncalibrated** logistic regression scores; empirical probability calibration has not been tested, and `Suspicious` labels on these controlled synthetic splits indicate samples requiring human verification rather than proof of forgery.

---

## 1. Validation-Set Model Comparison (`n = 390`: `130` familiar + `260` unseen validation templates)

Source: [phase3_validation_model_comparison.csv](../experiments/stage3_marksheet_model/reports/phase3_validation_model_comparison.csv)

| Model | Feature Set | Tuned Thr | Train Acc | Val Acc | Val Prec | Val Rec | Val F1 | Val AUC | Unseen Val Acc | Unseen Val F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`logistic_regression` (Selected)** | `forensic_no_global_97` | `0.35` | `0.8824` | `0.8462` | `0.8497` | `0.8410` | **`0.8454`** | `0.9126` | **`0.8500`** | **`0.8471`** |
| `logistic_regression` | `all_104` | `0.38` | `0.8852` | `0.8308` | `0.8377` | `0.8205` | `0.8290` | `0.9061` | `0.8231` | `0.8217` |
| `soft_voting_ensemble` | `forensic_no_global_97` | `0.35` | `0.9665` | `0.8436` | `0.8722` | `0.8051` | `0.8373` | `0.9214` | `0.8269` | `0.8207` |
| `soft_voting_ensemble` | `all_104` | `0.40` | `0.9588` | `0.8487` | `0.8908` | `0.7949` | `0.8401` | `0.9163` | `0.8269` | `0.8193` |
| `hist_gradient_boosting` | `all_104` | `0.36` | `0.9907` | `0.8487` | `0.8864` | `0.8000` | `0.8410` | `0.9119` | `0.8231` | `0.8145` |
| `gradient_boosting` | `forensic_no_global_97` | `0.51` | `0.9571` | `0.8513` | `0.9255` | `0.7641` | `0.8371` | `0.9037` | `0.8269` | `0.8101` |
| `random_forest` | `forensic_no_global_97` | `0.44` | `1.0000` | `0.8436` | `0.8988` | `0.7744` | `0.8320` | `0.8950` | `0.8231` | `0.8099` |
| `extra_trees` | `all_104` | `0.39` | `1.0000` | `0.8410` | `0.8889` | `0.7795` | `0.8306` | `0.8967` | `0.8192` | `0.8097` |
| `svm_rbf` | `all_104` | `0.49` | `0.8846` | `0.8333` | `0.8963` | `0.7538` | `0.8189` | `0.8860` | `0.8154` | `0.8000` |
| `mlp_classifier` | `all_104` | `0.46` | `0.8687` | `0.8231` | `0.8663` | `0.7641` | `0.8120` | `0.8822` | `0.8000` | `0.7851` |

> **Why `logistic_regression (forensic_no_global_97)` is the Official Selected Model:** It ranked highest on validation under the pre-registered selection score (highest `val_unseen_f1 = 0.8471` and lowest `train - val` overfitting gap `0.036`). Although `hist_gradient_boosting (all_104)` and `soft_voting_ensemble` subsequently scored higher on the held-out test set (`0.8923` and `0.8821` accuracy), **model selection must never be changed after seeing test scores**.

---

## 2. Independent Held-Out Test Evaluation (`n = 390`)

Source: [phase4_test_evaluation.json](../experiments/stage3_marksheet_model/reports/phase4_test_evaluation.json)

### Overall Selected Model Performance
- **Accuracy:** `0.8615` (`86.15%`) | **Precision:** `0.8310` | **Recall:** **`0.9077`** | **F1:** `0.8676` | **ROC-AUC:** `0.9425`
- **FPR / FNR:** `0.1846` / `0.0923` | **Confusion Matrix:** `TN = 159`, `FP = 36`, `FN = 18`, `TP = 177`
- **Per-Class:** Genuine (`0`): Prec `0.8983`, Rec `0.8154`, F1 `0.8548`; Manipulated (`1`): Prec `0.8310`, Rec `0.9077`, F1 `0.8676`

### Test Breakdown by Cohort
| Cohort | `n` | Accuracy | Precision | Recall | F1 | ROC-AUC | Confusion `(TN, FP, FN, TP)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `e3v1_unseen_resample` | `80` | `0.9750` | `0.9524` | `1.0000` | `0.9756` | `1.0000` | `(38, 2, 0, 40)` |
| `unseen_test_template` | `240` | `0.8417` | `0.7929` | `0.9250` | `0.8538` | `0.9405` | `(91, 29, 9, 111)` |
| `familiar_test` | `70` | `0.8000` | `0.8387` | `0.7429` | `0.7879` | `0.8669` | `(30, 5, 9, 26)` |

### Test Detection Rate by Manipulation Type
| Manipulation Type | `n` | True Label | Correct / Detected Rate | Flagged Manipulated | Flagged Genuine |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `e3v1_resample` | `40` | `1` | `1.0000` (`40/40`) | `40` | `0` |
| `erase_and_overwrite` | `26` | `1` | `1.0000` (`26/26`) | `26` | `0` |
| `resample_jpeg_patch` | `25` | `1` | `1.0000` (`25/25`) | `25` | `0` |
| `local_sharpen_or_blur_tamper` | `26` | `1` | `0.9615` (`25/26`) | `25` | `1` |
| `brightness_contrast_splice` | `26` | `1` | `0.8462` (`22/26`) | `22` | `4` |
| `retype_patch` | `26` | `1` | `0.7692` (`20/26`) | `20` | `6` |
| `copy_move_patch` | `26` | `1` | `0.7308` (`19/26`) | `19` | `7` |
| `none` (genuine specificity) | `195` | `0` | `0.8154` (`159/195`) | `36` | `159` |

### All 8 Models Benchmarked on Identical Test Split ([phase4_test_model_comparison.csv](../experiments/stage3_marksheet_model/reports/phase4_test_model_comparison.csv))
- `hist_gradient_boosting (all_104)`: Acc `0.8923`, Prec `0.9091`, Rec `0.8718`, F1 `0.8901`, AUC `0.9494`, Unseen-Tmpl Acc `0.8792`
- `soft_voting_ensemble (forensic_no_global_97)`: Acc `0.8821`, Prec `0.8706`, Rec `0.8974`, F1 `0.8838`, AUC `0.9466`, Unseen-Tmpl Acc `0.8708`
- `random_forest (forensic_no_global_97)`: Acc `0.8795`, Prec `0.8978`, Rec `0.8564`, F1 `0.8766`, AUC `0.9365`, Unseen-Tmpl Acc `0.8917`
- `gradient_boosting (all_104)`: Acc `0.8795`, Prec `0.9353`, Rec `0.8154`, F1 `0.8712`, AUC `0.9437`, Unseen-Tmpl Acc `0.8750`
- `logistic_regression (forensic_no_global_97)` *(Selected)*: Acc `0.8615`, Prec `0.8310`, Rec `0.9077`, F1 `0.8676`, AUC `0.9425`, Unseen-Tmpl Acc `0.8417`
- `extra_trees (all_104)`: Acc `0.8564`, Prec `0.8325`, Rec `0.8923`, F1 `0.8614`, AUC `0.9354`, Unseen-Tmpl Acc `0.8667`
- `svm_rbf (all_104)`: Acc `0.8410`, Prec `0.8244`, Rec `0.8667`, F1 `0.8450`, AUC `0.9211`, Unseen-Tmpl Acc `0.8125`
- `mlp_classifier (forensic_no_global_97)`: Acc `0.8051`, Prec `0.7532`, Rec `0.9077`, F1 `0.8233`, AUC `0.9225`, Unseen-Tmpl Acc `0.7708`

---

## 3. E3 v1 vs Stage 3 Comparison

| Evaluation Slice | E3 v1 Coverage | E3 v1 Inconclusive | E3 v1 Decisive F1 | Stage 3 Coverage | Stage 3 Acc | Stage 3 Prec | Stage 3 Rec | Stage 3 F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `overall_test_all_390` | `19.74%` | `313 / 390` | `0.8919` | `100.0%` | `0.8615` | `0.8310` | `0.9077` | `0.8676` |
| `e3v1_unseen_resample_80` | `96.25%` | `3 / 80` | `0.8919` | `100.0%` | `0.9750` | `0.9524` | `1.0000` | `0.9756` |
| `unseen_test_template_240` | `0.00%` | `240 / 240` | `N/A` | `100.0%` | `0.8417` | `0.7929` | `0.9250` | `0.8538` |
| `familiar_test_70` | `0.00%` | `70 / 70` | `N/A` | `100.0%` | `0.8000` | `0.8387` | `0.7429` | `0.7879` |

---

## 4. Robustness Evaluation (`120` Paired Held-Out Test Images per Condition)

Source: [phase5_robustness_results.csv](../experiments/stage3_marksheet_model/reports/phase5_robustness_results.csv)

| Condition | Accuracy | Precision | Recall | F1 | Genuine FPR | Confusion `(TN, FP, FN, TP)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `rotation_2deg` (`±2.2°`) | `0.8667` | `0.8793` | `0.8500` | `0.8644` | `0.1167` | `(53, 7, 9, 51)` |
| `resize_1400` (`1400 px` width) | `0.8417` | `0.8361` | `0.8500` | `0.8430` | `0.1667` | `(50, 10, 9, 51)` |
| `scan_noise` (`σ = 5.5`) | `0.8333` | `0.8704` | `0.7833` | `0.8246` | `0.1167` | `(53, 7, 13, 47)` |
| `resize_750` (`750 px` width) | `0.8167` | `0.7879` | `0.8667` | `0.8254` | `0.2333` | `(46, 14, 8, 52)` |
| `photocopy_degrade` (grayscale contrast) | `0.8000` | `0.9286` | `0.6500` | `0.7647` | `0.0500` | `(57, 3, 21, 39)` |
| `jpeg_q50` (heavy `Q=50` recompress) | `0.7750` | `0.7143` | `0.9167` | `0.8029` | `0.3667` | `(38, 22, 5, 55)` |

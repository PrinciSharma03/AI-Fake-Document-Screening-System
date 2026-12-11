# E3 methodology: synthetic scans and edit traces

Files: `src/data_processing/e3_generate.py`, `src/data_processing/e3_features.py`, `src/evaluation/run_e3.py`, `src/evaluation/run_e3_final.py`, `src/evaluation/train_e3_corrected.py`, `src/prediction/predict.py`.
Data (not included in repository / ZIP): `data/raw/e3/` (images, labels), `data/processed/e3/` (extracted feature CSVs). Original dataset (E0-E2) unchanged. Deployed model artifact: `models/screening_model.joblib`.

## 1. Clean page
A fictional marksheet is drawn by draw_marksheet() (1000 x 1300 px; name, roll number, 5 subjects with marks and grades, total, percentage, result). All names and marks are invented.

## 2. Scan / photo simulation (same recipe for genuine and forged)
Per document, parameters are drawn from these ranges (uniform): rotation +-0.3 degrees; Gaussian blur sigma 0.4 to 1.2 px; Gaussian noise sigma 2 to 8 grey levels; contrast factor 0.92 to 1.08; brightness shift -10 to +10; final JPEG quality 60 to 90.
A forged copy starts from the SAME scanned page as its genuine twin and is saved with the SAME JPEG quality, so both classes share format, size and compression recipe.

## 3. Forgery styles (one field is changed: name, roll number, one subject mark, or total)
| Style | Used in | How the edit is made | Trace it leaves |
|---|---|---|---|
| 1 retype | training | Cover the field with the local paper colour, type the new value in the same font and size, blur it by sigma 0.3 to 1.0, add noise at 20% to 50% of the page noise | Patch is smoother and less noisy than the scan around it |
| 2 paste | training | Copy the same field from a different document's scan, shift it by up to 2 px, blend the border over 4 px | Patch carries another scan's noise, brightness and blur |
| 3 resample | UNSEEN test | Draw the new value at 2x size, shrink with area interpolation, JPEG-compress the patch alone at quality 35 to 55 | Resampling and local compression artifacts |

## 4. Splits
- Train: 60 groups (60 genuine + 60 forged; styles 1 and 2 alternate). Evaluated with grouped 5-fold cross-validation.
- Unseen test: 40 NEW groups (40 genuine + 40 forged, style 3 only). Group ids never appear in training.
- An original and its forged copy share one group_id and are never separated.

## 5. Features
- Baseline (5 whole-page features): `blur_score`, `noise_level`, `edge_density`, `contrast`, and `ocr_confidence` from `src/feature_extraction/feature_extraction.py`. These are not fed to the E3 SVM classifier, but `blur_score` and `ocr_confidence` remain available at inference time for image-quality checks (`Inconclusive` if `blur_score < 5.0` or `ocr_confidence < 70.0`).
- Regional (40 features): 10 document regions (`name`, `roll_no`, `marks_1` through `marks_5`, `total`, `percentage`, `result`) x 4 regional measures (`bg` median background intensity, `ink` 5th-percentile intensity, `noise` Gaussian-residual standard deviation, `edge` Canny edge pixel share) = 40 features.
- Relative (40 features): for each of the 10 regions, 4 relative measures comparing the region patch against a 12-pixel surrounding background band (`_bg_delta`, `_ink_contrast`, `_noise_delta`, `_edge_delta`, computed on the spatial image before masking) = 40 features.
- Total extracted features: 85 (5 baseline + 40 regional + 40 relative).
- Final E3 SVM input: the 40 relative features only (`StandardScaler` + RBF `SVC(probability=True, random_state=42)` in `src/evaluation/train_e3_corrected.py`).

## 6. Evaluation and recorded results
- Models compared: Logistic Regression, Random Forest, and SVM using accuracy, precision, recall, F1, and confusion matrix (ROC-AUC is not recorded in the project reports).
- Grouped 5-fold cross-validation results (training styles `retype` and `paste`, 120 documents / 60 groups): recorded in `reports/e3_results_table.csv` (and `reports/e3_model_selection.csv` for pre-correction hyperparameter search). For the corrected 40-relative-feature SVM configuration (`E3_corrected_relative`), grouped 5-fold CV recorded accuracy `0.717`, precision `0.861`, recall `0.517`, F1 `0.646`, confusion matrix `[[55, 5], [29, 31]]`.
- Held-out unseen-style test results (`resample` style, 80 documents / 40 groups):
  - Pre-correction tuned model (`reports/e3_final_results.csv`, SVM with `C=100` on old unmasked-band features): accuracy `0.800`, precision `0.853`, recall `0.725`, F1 `0.784`, confusion matrix `[[35, 5], [11, 29]]`.
  - Corrected deployed model (`models/screening_model.joblib` from `train_e3_corrected.py`): held-out unseen-style test score is unavailable (not recorded after the spatial-mask feature fix, and the E3 raw/processed dataset is not included in the repository).

## 7. Limitations
- Everything is synthetic; results show detection of the simulated traces, not of real forgeries. Real-world marksheets have NOT been validated.
- Region boxes follow our own template and need a fixed portrait layout (1000 px scaled width, minimum scaled height 954 px; rotation is kept very small for this reason). Other layouts would need alignment or field detection.
- Style 3 (`resample`) shares the property that the patch was generated separately with styles 1 and 2, so it is unseen as a specific style but not completely unrelated.
- 80 unseen test rows give about +-9 to +-11 points of statistical uncertainty.
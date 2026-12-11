# Known Limitations & Risks — EduDoc E3

This document states the verified technical and scientific constraints of both E3 v1 and the Stage 3 experimental marksheet model.

---

## 1. Synthetic-Only Dataset Scope (No Real-World Validation Yet)

- All `2,600` Stage 3 images (`2,400` Indian multi-template renders + `200` Northfield E3 v1 renders) and E3 v1's training corpus are **synthetic**.
- No public real-world academic marksheet forgery dataset with verified provenance and PII clearance was available; public generic tampering datasets (CASIA, NIST16, receipts, IDs) and unverified OCR bounding-box sets were intentionally excluded.
- Real camera captures (moiré, paper creases, wet-ink stamps, laminated glare, camera autofocus blur) and real PDF rasterizations have **not** been empirically tested yet.

## 2. Targets vs Achieved Stage 3 Metrics

- Held-out independent test **recall (`90.77%`)** exceeded the `>90%` goal (`92.50%` on unseen templates; `100.0%` on `e3v1_unseen_resample`).
- **Accuracy (`86.15%`)** and **precision (`83.10%`)** did not reach `>90%` for the validation-selected `LogisticRegression` (`threshold = 0.35`):
  - **Borderline False Positives (`18.46%` FPR):** Tuning the threshold to `0.35` on validation maximized F1 and manipulated recall at the cost of flagging genuine samples in the `35%–50%` score band (exemplified by `S3_TMPL_STATE12_TEST_1081_G.jpg` at `44.05%`).
  - **Uncalibrated Probability Scores:** Output probabilities (`predict_proba`) come directly from `LogisticRegression` (`sigmoid(w^T z + b)`) and have **not** undergone empirical calibration testing (no reliability curves, ECE, or Platt/isotonic recalibration verified).
  - **Screening Indicator Only:** Automated `Suspicious` outputs are decision-support signals for human document inspection, not proof of forgery, and false negatives (`9.23%` overall test FNR) still occur.
  - **Hardest Forgery Mode (`copy_move_patch`, `73.08%` recall):** Same-template scanned cell splices sharing matching paper tone, font, and post-edit JPEG recompression leave subtle cues (`7 / 26` missed on test).
  - *(Note: Non-selected candidates such as `HistGradientBoosting (all_104)` reached `89.23%` accuracy / `90.91%` precision / `87.18%` recall on test, showing non-linear tree interactions reduce false positives if tuned across larger multi-institution validation folds.)*

## 3. Degradation & Robustness Limits

- **Heavy JPEG Recompression (`jpeg_q50`):** Repeated `Q=50` recompression elevates genuine false-positive rate to `36.67%` because strong `8x8` block quantization introduces local residual variance that mimics splice artifacts at threshold `0.35`.
- **Photocopy Degradation (`photocopy_degrade`):** Grayscale conversion + high contrast drops recall to `65.00%` by washing out chroma-tint mismatches and delicate background-noise transitions.
- **Downscaling (`resize_750`):** Resampling below 1000 px softens sub-pixel stroke sharpness cues (`23.33%` genuine FPR, `86.67%` recall).

## 4. E3 v1 Production Model Constraints

- Deployed `app.py` (`models/screening_model.joblib`) relies on 10 fixed `(x, y)` coordinates (`REGIONS` in `src/data_processing/e3_features.py`) calibrated strictly to 1000x1300 *Northfield University* images (`MAX_SUPPORT_DISTANCE = 8.0`).
- Consequently, on Stage 3's held-out multi-board/college test images (`310` non-Northfield images), E3 v1 returned `Inconclusive` on **`100%` (`310/310`)**.

## 5. Software & Environment Constraints

- **Hardware & Packages:** Developed on a CPU-only Windows Python `3.13.15` environment without `torch`, `torchvision`, `xgboost`, `lightgbm`, or `catboost`; deep CNN/ViT models were not trained.
- **Runtime OCR Dependency:** Both E3 v1 and Stage 3 require local `Tesseract OCR` (`pytesseract`); Stage 3 batch feature extraction (`2,600` images) takes ~12–13 minutes across 8 workers.
- **Stage 2.2 Windows Sandbox Notes:**
  - `os.symlink()` fails with `OSError(22)` in unprivileged Windows shells, so Stage 2.2's symlink-escape test verifies `Path.resolve()` containment via mock fallback on unprivileged Windows hosts.
  - Running commands concurrently while `test_screening_pipeline.py` checks `tempfile.gettempdir()` parity can introduce transient sandbox certificate files (`exebox-cert-*.crt`) in `%TEMP%`; run `unittest` sequentially.

## 6. Compact Submission Archive Scope

- This archive retains `metadata_stage3.csv`, `stage3_features.csv`, all 14 evaluation reports, and **9 representative synthetic sample images** (saving ~390 MB of generated JPEGs and ~117 MB of non-selected comparison `.joblib` bundles). Full Stage 3 test/robustness re-execution requires regenerating the 2,600-image corpus first.

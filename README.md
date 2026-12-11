# EduDoc E3 — Academic Marksheet Manipulation Screening System (Submission Package)

> **Model switch (Stage 3 now powers the web app):** `app.py` calls `src/prediction/predict.predict_image()`, which uses the Stage 3 model (`src/prediction/stage3_adapter.py`) by default. Set `EDUDOC_MODEL_VERSION=e3_v1` to run the original E3 v1 model (rollback). Stage 3 has no template-OOD gate (UI shows it as Unavailable), uses its own quality floor (blur >= 5.0, OCR conf >= 40), its 18.46% synthetic false-positive rate applies, and it has not been validated on real marksheets. See `reports/stage3_app_integration.md`.

EduDoc is a Python and scikit-learn research prototype for screening potentially manipulated academic marksheets across Indian secondary board (Class 10 / Class 12), university semester, and college result formats.

> **Critical Dataset, Calibration & Responsible-Use Notices**
> - **Compact 9-Image Sample Package (Not the Complete 2,600-Image Corpus):** This submission archive ships **9 of the 2,600 synthetic Stage 3 images** for sample inference, live app demonstration, and automated unit tests, alongside the complete `metadata_stage3.csv` (`2,600` rows), pre-extracted `stage3_features.csv` (`2,600 x 104` features), and all `14` Stage 3 evaluation reports. Re-running full Stage 3 evaluation (`evaluate_stage3`) or robustness sweeps (`robustness`) requires regenerating the full synthetic image corpus (`build_dataset`) and, for multi-model comparison tables, retraining the excluded comparison models.
> - **Synthetic-Only Validation (No Real-World Validation):** Both E3 v1 and Stage 3 were trained and evaluated exclusively on **controlled synthetic data** (`0` real student marksheets or personal data included). Reported metrics do **not** validate detection performance on real-world scans, mobile photos, or institutional documents.
> - **Human Review Screening Indicator Only:** Automated `Suspicious` predictions are decision-support triage indicators for human review — **never** standalone proof of academic forgery.
> - **Uncalibrated Probability Scores:** Stage 3 `risk_score_pct` outputs are raw **uncalibrated** `LogisticRegression.predict_proba()` scores (`sigmoid(w^T z + b)`); empirical calibration (reliability curves, ECE, Platt/isotonic calibration) has not been tested.
> - **Observed Error & Degradation Limits:** Held-out synthetic test errors include `18.46%` FPR and `9.23%` FNR, with lower recall on `copy_move_patch` (`73.08%`) and `photocopy_degrade` (`65.00%`), and elevated false positives under `Q=50` JPEG recompression (`36.67%` genuine FPR).

---

## 1. Architecture & Workflow Model Separation

| Track / Workflow | Entrypoint | Active Model Artifact | Model SHA-256 |
| :--- | :--- | :--- | :--- |
| **E3 v1 Web App (rollback model)** | `app.py` (`src/prediction/predict.py`, `EDUDOC_MODEL_VERSION=e3_v1`) | `models/screening_model.joblib` (`RBF SVM`, 40 fixed-region relative features, `MAX_SUPPORT_DISTANCE = 8.0`) | `cc1ca4111b165cb21bdcad1835d45367bc8d10bc5870c93e69379d81e05ac328` |
| **E3 v2 Data & Eval Infrastructure** | `src/v2/` (`data/v2/` empty staging + template) | Infrastructure only (no model trained; `34` unit tests) | `N/A` |
| **Stage 3 Experimental CLI (Marksheets Only)** | `experiments/stage3_marksheet_model/predict_experimental.py` | `experiments/stage3_marksheet_model/models/stage3_selected_best_model.joblib` (`LogisticRegression(C=0.5)`, `97` forensic features, threshold `0.35`) | `6f06ce73c54e89108c9fd4708b8ddd12aa34e0d38d5ba3187bc2dee85e2118d1` |

- **Why `models/backups/screening_model_e3_v1.joblib.bak` is Included:** Two existing integrity tests (`tests/v2/test_infrastructure_v2.py::test_e3_v1_model_backup_and_artifact_intact` and `experiments/stage3_marksheet_model/tests/test_stage3_pipeline.py::test_e3_v1_production_artifacts_untouched`) explicitly verify that `models/backups/screening_model_e3_v1.joblib.bak` exists and matches `models/screening_model.joblib` by SHA-256 (`cc1ca4111b165cb21bdcad1835d45367bc8d10bc5870c93e69379d81e05ac328`). Including it allows all `46` unit tests to pass out of the box.
- **Excluded Artifacts:** All `16` non-selected Stage 3 `.joblib` comparison models (~`116.85 MiB`), `2,591` remaining generated synthetic JPEGs (~`390 MiB`), legacy pre-E3 scripts (`preview_app.py`, `ocr/`, `preprocessing/`, `src/training/train_model.py`, certificate/ID-card generators), external backups, and `__pycache__` directories are excluded. Full SHA-256 hashes of every packaged file are recorded in [`SUBMISSION_MANIFEST.csv`](SUBMISSION_MANIFEST.csv).

---

## 2. Verified Environment & Dependencies

Verified on:
- **Python:** `3.13.15` (`tags/v3.13.15:4061bc4`, 64-bit Windows)
- **Tesseract OCR:** `tesseract v5.4.0.20240606`
- **Python Packages (`requirements.txt` verified via `pip check`):** `Flask==3.1.3`, `opencv-python==5.0.0.93`, `numpy==2.5.4`, `pandas==3.1.1`, `joblib==1.6.0`, `scikit-learn==1.9.1`, `Pillow==13.0.0`, `pytesseract==0.3.13`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `pymupdf==1.28.2`

---

## 3. Installation & Verified Execution Commands

Run from the extracted package root (`EduDoc_E3_Academic_Submission/`):

```powershell
# 1. Install dependencies (ensure Tesseract OCR is also installed on PATH or set TESSERACT_CMD)
pip install -r requirements.txt

# 2. Run E3 v1 + E3 v2 test suite (42 tests; run standalone to avoid concurrent %TEMP% interference)
python -m unittest discover -s tests -t . -v

# 3. Run Stage 3 experimental pipeline tests (4 tests)
python -m unittest discover -s experiments\stage3_marksheet_model\tests -t . -v

# 4. Run Stage 3 experimental inference on BOTH included sample marksheets (CLI only)
python -m experiments.stage3_marksheet_model.predict_experimental --image experiments\stage3_marksheet_model\dataset\data\synthetic_indian_marksheets\test\tmpl_state12_test\S3_TMPL_STATE12_TEST_1081_M.jpg
python -m experiments.stage3_marksheet_model.predict_experimental --image experiments\stage3_marksheet_model\dataset\data\synthetic_indian_marksheets\test\tmpl_state12_test\S3_TMPL_STATE12_TEST_1081_G.jpg

# 5. Start live Flask web app (Stage 3 by default; set EDUDOC_MODEL_VERSION=e3_v1 to roll back) on http://127.0.0.1:5000 (upload samples in .../e3_v1_synthetic/test/)
python app.py
```

---

## 4. Key Verified Stage 3 Benchmarks (From Complete 2,600-Image Synthetic Study)

- **Validation (`n = 390`):** Accuracy `0.8462`, Precision `0.8497`, Recall `0.8410`, F1 `0.8454`, ROC-AUC `0.9126`; Unseen Validation Templates (`n = 260`): Accuracy `0.8500`, F1 `0.8471`.
- **Independent Held-Out Test (`n = 390`):** Accuracy **`0.8615`**, Precision **`0.8310`**, Recall **`0.9077`**, F1 **`0.8676`**, ROC-AUC **`0.9425`** (`FPR = 0.1846`, `FNR = 0.0923`); Unseen Test Templates (`n = 240`): Accuracy `0.8417`, Recall `0.9250`, ROC-AUC `0.9405` (vs E3 v1 `0.00%` decisive coverage); E3 v1 Unseen Resample Cohort (`n = 80`): Accuracy `0.9750`, Recall `1.0000`, F1 `0.9756`.
- **Saved Reports Included:** [`phase3_validation_model_comparison.csv`](experiments/stage3_marksheet_model/reports/phase3_validation_model_comparison.csv), [`phase4_test_evaluation.json`](experiments/stage3_marksheet_model/reports/phase4_test_evaluation.json), [`phase4_test_model_comparison.csv`](experiments/stage3_marksheet_model/reports/phase4_test_model_comparison.csv), [`phase5_robustness_results.csv`](experiments/stage3_marksheet_model/reports/phase5_robustness_results.csv), [`stage3_final_report.md`](experiments/stage3_marksheet_model/reports/stage3_final_report.md).

---

## 5. Regenerating the Complete Synthetic Dataset (When Needed)

Because only 9 sample images are included in this compact package, regenerate the 2,600 synthetic images and optionally retrain comparison models before running `evaluate_stage3` or `robustness`:

```powershell
python -m experiments.stage3_marksheet_model.dataset.build_dataset
$env:OMP_THREAD_LIMIT="1"
python -u -m experiments.stage3_marksheet_model.features.extract_features_batch
python -u -m experiments.stage3_marksheet_model.training.train_compare
python -u -m experiments.stage3_marksheet_model.evaluation.evaluate_stage3
python -u -m experiments.stage3_marksheet_model.evaluation.robustness
```

*(Regeneration uses fixed configured seeds, though cross-machine byte-for-byte identical image/metric output is not claimed without cross-platform verification.)*

---

## 6. Documentation Index

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- [docs/ML_PIPELINE.md](docs/ML_PIPELINE.md)
- [docs/MODEL_EVALUATION.md](docs/MODEL_EVALUATION.md)
- [docs/EXECUTION_GUIDE.md](docs/EXECUTION_GUIDE.md)
- [docs/FILE_STRUCTURE.md](docs/FILE_STRUCTURE.md)
- [docs/LIMITATIONS.md](docs/LIMITATIONS.md)

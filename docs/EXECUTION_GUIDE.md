# Execution Guide — EduDoc E3 (Compact Submission Package)

Run all commands below from the extracted package root directory (`EduDoc_E3_Academic_Submission/`).

Verified runtime environment used during packaging verification:
- **Python:** `3.13.15` (`MSC v.1944 64 bit`)
- **OCR Engine:** `Tesseract OCR v5.4.0.20240606` (`pytesseract==0.3.13`)
- **Key Libraries:** `Flask==3.1.3`, `opencv-python==5.0.0.93`, `numpy==2.5.4`, `pandas==3.1.1`, `joblib==1.6.0`, `scikit-learn==1.9.1`, `Pillow==13.0.0`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `pymupdf==1.28.2`

---

## 1. Environment & Test Suite Verification

```powershell
# Install Python dependencies
pip install -r requirements.txt

# Run E3 v1 + E3 v2 test suite (42 tests; run standalone so concurrent %TEMP% writes do not interfere)
python -m unittest discover -s tests -t . -v

# Run Stage 3 experimental pipeline tests (4 tests)
python -m unittest discover -s experiments\stage3_marksheet_model\tests -t . -v
```

*(If Tesseract is in a non-standard path, set `$env:TESSERACT_CMD="C:\Program Files\Tesseract-OCR\tesseract.exe"` before running.)*

---

## 2. Live Web Application (E3 v1 Production Baseline)

```powershell
# Launch Flask app using models/screening_model.joblib
python app.py
```

- Open `http://127.0.0.1:5000` in a browser and upload JPG/JPEG/PNG marksheets (under 5 MB).
- **Workflow Model:** Uses `models/screening_model.joblib` (`RBF SVM`, 40 fixed-layout relative features, `MAX_SUPPORT_DISTANCE = 8.0`).
- **Sample Inputs Included:** `experiments/stage3_marksheet_model/dataset/data/e3_v1_synthetic/test/` contains 4 *Northfield University* 1000x1300 synthetic test marksheets (`E3V1_TEST_001_genuine.jpg`, `E3V1_TEST_001_manip.jpg`, `E3V1_TEST_002_genuine.jpg`, `E3V1_TEST_002_manip.jpg`). Other marksheet templates intentionally return `Inconclusive`.

---

## 3. Stage 3 Experimental Inference CLI (Marksheets Only)

Runs the validation-selected `LogisticRegression` (`stage3_selected_best_model.joblib`, `forensic_no_global_97`) experimental bundle without modifying `app.py` or E3 v1. Output `risk_score_pct` is an **uncalibrated** probability score intended strictly as a human-review screening indicator:

```powershell
# Sample 1: Held-out unseen template MANIPULATED synthetic marksheet
python -m experiments.stage3_marksheet_model.predict_experimental --image experiments\stage3_marksheet_model\dataset\data\synthetic_indian_marksheets\test\tmpl_state12_test\S3_TMPL_STATE12_TEST_1081_M.jpg

# Sample 2: Held-out unseen template GENUINE synthetic marksheet (borderline 44.05% score example)
python -m experiments.stage3_marksheet_model.predict_experimental --image experiments\stage3_marksheet_model\dataset\data\synthetic_indian_marksheets\test\tmpl_state12_test\S3_TMPL_STATE12_TEST_1081_G.jpg
```

---

## 4. Regenerating the Full Stage 3 Corpus & Re-Running Evaluation

> **Compact Package Dataset Notice:** This compact submission includes **9 of the 2,600 synthetic Stage 3 images** plus full `metadata_stage3.csv` (`2,600` rows) and `stage3_features.csv` (`2,600 x 104` features). Full test evaluation (`evaluate_stage3`) and robustness sweeps (`robustness`) require the full 2,600-image corpus and, for multi-model comparison tables, the 16 non-selected comparison models excluded from this archive.

If you want to regenerate all synthetic images, re-extract features, retrain all comparison models, and re-run evaluation from scratch:

```powershell
# Step 1: Source audit and full 2,600-image synthetic corpus generation (uses fixed seeds in config/generators)
python -m experiments.stage3_marksheet_model.dataset.build_dataset

# Step 2: Parallel extraction of 104 layout-agnostic forensic features (~12 min on 8 workers)
$env:OMP_THREAD_LIMIT="1"
python -u -m experiments.stage3_marksheet_model.features.extract_features_batch

# Step 3: Train & compare all 8 models across forensic_no_global_97 and all_104
python -u -m experiments.stage3_marksheet_model.training.train_compare

# Step 4: Re-run independent held-out test evaluation (390 images) & E3 v1 side-by-side comparison
$env:OMP_THREAD_LIMIT="1"
python -u -m experiments.stage3_marksheet_model.evaluation.evaluate_stage3

# Step 5: Re-run 6-condition robustness suite (120 paired test images per condition)
$env:OMP_THREAD_LIMIT="1"
python -u -m experiments.stage3_marksheet_model.evaluation.robustness
```

*(Cross-machine byte-for-byte regeneration equivalence is not guaranteed because image rendering and OCR depend on local OS font/OpenCV/Tesseract builds. For E3 v2 dataset ingestion & schema CLI help, run `python -m src.v2.dataset.ingest_manifest --help`.)*

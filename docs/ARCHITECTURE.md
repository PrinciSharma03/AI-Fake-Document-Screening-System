# System Architecture — EduDoc E3

EduDoc is organized into **three strictly decoupled layers** so experimental marksheet R&D never alters live E3 v1 screening behavior or E3 v2 dataset governance guarantees.

```mermaid
flowchart LR
    subgraph Prod["1. E3 v1 Production (Untouched)"]
        A1["app.py (/ & /predict)"] --> A2["src/prediction/predict.py"]
        A2 --> A3["src/data_processing/e3_features.py (85 raw -> 40 relative)"]
        A2 --> A4["models/screening_model.joblib (RBF SVM, MAX_SUPPORT_DISTANCE=8.0)"]
    end

    subgraph V2["2. E3 v2 Infrastructure (Stages 1-2.2)"]
        B1["src/v2/ingestion/document_loader.py"] --> B2["src/v2/dataset/deduplicate.py"]
        B2 --> B3["src/v2/dataset/schema.py + privacy.py"]
        B3 --> B4["src/v2/dataset/split_dataset.py"]
        B4 --> B5["src/v2/evaluation/protocols.py"]
    end

    subgraph S3["3. Stage 3 Experimental (Marksheets Only)"]
        C1["dataset/build_dataset.py (2,600 marksheets)"] --> C2["preprocessing/normalize.py"]
        C2 --> C3["features/forensic_features.py (104 -> 97 layout-agnostic)"]
        C3 --> C4["training/train_compare.py (8 models)"]
        C4 --> C5["evaluation/evaluate_stage3.py + robustness.py"]
        C4 --> C6["predict_experimental.py"]
    end
```

---

## 1. E3 v1 Production Baseline (Live Web App)

- **Web Entrypoint:** [app.py](../app.py) serves `/` ([templates/index.html](../templates/index.html)) and `/predict` ([templates/result.html](../templates/result.html)), accepting `.jpg`, `.jpeg`, `.png` uploads up to 5 MB and cleaning temporary files in `finally`.
- **Prediction Engine:** [predict_image()](../src/prediction/predict.py) resizes uploads to 1000 px width, extracts 85 baseline + fixed-template box features (`REGIONS` in [src/data_processing/e3_features.py](../src/data_processing/e3_features.py)), verifies `ocr_confidence >= 70.0`, `blur_score >= 5.0`, and support-vector feature distance `<= MAX_SUPPORT_DISTANCE` (`8.0`), returning `Genuine-looking`, `Suspicious` (`risk_score >= 50.0%`), or `Inconclusive`.
- **Model Artifact:** [models/screening_model.joblib](../models/screening_model.joblib) and identical backup [models/backups/screening_model_e3_v1.joblib.bak](../models/backups/screening_model_e3_v1.joblib.bak) (SHA-256 `cc1ca4111b165cb21bdcad1835d45367bc8d10bc5870c93e69379d81e05ac328`).

## 2. E3 v2 Dataset & Evaluation Infrastructure (`src/v2/`)

Built during Stages 1–2.2 in preparation for future 6,000+ document collection:
- **Ingestion:** `ingest_document()` in [document_loader.py](../src/v2/ingestion/document_loader.py) handles JPG/JPEG/PNG plus digital/scanned/hybrid multi-page PDFs with staging rollback, size/page caps, and EXIF/PDF metadata sanitization.
- **Deduplication:** [deduplicate.py](../src/v2/dataset/deduplicate.py) separates exact SHA-256 byte matches, decoded `pixel_sha256` matches, and local-block-NCC-verified near-duplicates from template lookalikes.
- **Schema & Privacy:** [schema.py](../src/v2/dataset/schema.py) enforces path containment (rejecting `..` traversal, out-of-root paths, drive-letter escapes, and symlink escapes), identifier normalization, label/format consistency, and mandatory test/PDF columns. [privacy.py](../src/v2/dataset/privacy.py) checks `.gitignore` rules and PII leakage.
- **Splitting & Protocols:** [split_dataset.py](../src/v2/dataset/split_dataset.py) creates deterministic order-invariant leakage units (`LUNIT_<hash>`) and isolates 4 evaluation cohorts (`familiar_institution_unseen_group`, `unseen_template`, `unseen_institution`, `external_real_world`), scored at document level by [protocols.py](../src/v2/evaluation/protocols.py).

## 3. Stage 3 Experimental Marksheet-Only Pipeline (`experiments/stage3_marksheet_model/`)

- **Domain & Design:** Replaces hardcoded `(x, y)` template coordinates with dynamic OCR word-box detection (`0.65x` Tesseract `--psm 6`), `7x7` ink-halo-excluded clean paper masking, multi-scale JPEG ELA (`Q=90, 75, 95`), `24x24` grid neighbor jumps, same-column vertical peer comparisons, and `8x8` JPEG/FFT artifacts.
- **Separation Guarantee:** Every experimental script, dataset, feature CSV, `.joblib` bundle, report, test, and standalone CLI (`predict_experimental.py`) lives under `experiments/stage3_marksheet_model/`. See [integration_plan.md](../experiments/stage3_marksheet_model/reports/integration_plan.md) for the future approval-gated integration path.

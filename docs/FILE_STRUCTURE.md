# Submission Package File Structure & Inventory

This compact submission archive preserves identical relative module paths from the main repository so all imports, unit tests, and CLI commands run out of the box without altering path resolution.

| Directory / File | Classification | Compact Package Contents |
| :--- | :--- | :--- |
| `app.py`, `templates/`, `static/` | **E3 v1 Production UI** | Flask web interface (`/` and `/predict`, 5 MB upload cap). |
| `src/prediction/predict.py`, `src/feature_extraction/`, `src/data_processing/`, `src/evaluation/` | **E3 v1 Core & Baseline Scripts** | Inference, feature extraction, synthetic Northfield generator, E0–E3 baseline evaluation (legacy `generate_certificates.py` & `generate_id_cards.py` excluded). |
| `models/screening_model.joblib` | **E3 v1 Production Model** | Selected E3 v1 RBF SVM (`42,267` B). |
| `models/backups/screening_model_e3_v1.joblib.bak` | **Test-Required E3 v1 Backup Copy** | Identical copy (`42,267` B) retained because `tests/v2/test_infrastructure_v2.py` and `experiments/stage3_marksheet_model/tests/test_stage3_pipeline.py` verify its SHA-256 against `screening_model.joblib`. |
| `src/v2/`, `tests/v2/`, `data/v2/` | **E3 v2 Infrastructure** | Ingestion, schema validation, deduplication, splitting, privacy checks, protocol evaluator (`34` tests), and empty `data/v2/` schema template (`0` real documents). |
| `data/raw/labels.csv`, `reports/` | **E3 v1 Baseline Metadata & Reports** | Synthetic E3 labels (`120` rows) and historical E0–E3 benchmark logs/plots (`20` files). |
| `experiments/stage3_marksheet_model/*.py`, `dataset/*.py`, `preprocessing/`, `features/`, `training/`, `evaluation/`, `tests/` | **Stage 3 Marksheet Pipeline Code** | Complete layout-agnostic forensic pipeline source code and `4` regression tests. |
| `experiments/stage3_marksheet_model/dataset/metadata_stage3.csv`, `features/stage3_features.csv` | **Full Dataset Metadata & Features** | Complete metadata (`2,600` rows) and pre-extracted feature matrix (`2,600 x 104`) from the Stage 3 study. |
| `experiments/stage3_marksheet_model/dataset/data/` | **Curated Synthetic Sample Images (`9` of `2,600`)** | `4` Northfield E3 v1 test samples + `5` Stage 3 Indian board/college test samples required by unit tests and documented CLI demos (`2,591` remaining JPEGs excluded; see `docs/EXECUTION_GUIDE.md`). |
| `experiments/stage3_marksheet_model/models/stage3_selected_best_model.joblib` | **Selected Stage 3 Model** | Official validation-selected `LogisticRegression` bundle (`7,134` B; all `16` non-selected comparison `.joblib` bundles excluded). |
| `experiments/stage3_marksheet_model/reports/` | **Stage 3 Evaluation Reports** | All `14` Phase 1–5 JSON/CSV/Markdown artifacts. |
| `README.md`, `docs/`, `requirements.txt`, `.gitignore`, `SUBMISSION_MANIFEST.csv` | **Documentation, Dependencies & Manifest** | Submission guides, dependency specification, and SHA-256 manifest of all included files. |

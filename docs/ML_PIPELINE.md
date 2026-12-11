# Stage 3 Marksheet-Only ML Pipeline Specification

Complete end-to-end execution map for [experiments/stage3_marksheet_model/](../experiments/stage3_marksheet_model/config.py).

---

## Stage 1 — Configuration & Source Audit

- **Files:** [config.py](../experiments/stage3_marksheet_model/config.py), [dataset/sources_audit.py](../experiments/stage3_marksheet_model/dataset/sources_audit.py)
- **Definitions:** `TEMPLATE_SPECS` (`12` institutional marksheet templates across `class10_board`, `class12_board`, `university_semester`, `college_result`), `ALLOWED_DOCUMENT_TYPES`, `MANIPULATION_TYPES`, `RANDOM_SEED = 42`.
- **Outputs:** [reports/phase1_source_audit.json](../experiments/stage3_marksheet_model/reports/phase1_source_audit.json), [reports/phase1_source_audit.md](../experiments/stage3_marksheet_model/reports/phase1_source_audit.md).

## Stage 2 — Dataset Generation, Deduplication & Group-Aware Splitting

- **Files:** [dataset/marksheet_generator.py](../experiments/stage3_marksheet_model/dataset/marksheet_generator.py), [dataset/build_dataset.py](../experiments/stage3_marksheet_model/dataset/build_dataset.py)
- **Key Functions:**
  - `generate_student_record()` & `render_clean_marksheet()` — renders synthetic marksheets across 5 visual architectures (`classic_board`, `bordered_ledger`, `theory_practical`, `university_credits`, `compact_college`) using Windows system fonts with zero real PII.
  - `sample_capture_params()` & `apply_capture_simulation()` — rotation (`-1.6` to `+1.6` deg), Gaussian blur (`sigma 0.35..1.15`), illumination gradient (`±6%`), photocopy mix (`18%` of samples), Gaussian noise (`2.0..7.5`), matched JPEG round-trip (`Q=64..92`).
  - `apply_controlled_tampering()` — injects one localized edit using `retype_patch`, `copy_move_patch` (strictly same-split donor), `resample_jpeg_patch`, `erase_and_overwrite`, `brightness_contrast_splice`, or `local_sharpen_or_blur_tamper`, re-encoded at the twin's identical JPEG quality.
  - `_reproduce_e3_v1_dataset()` — generates E3 v1's 200 Northfield University images (`TRAIN_SEED=1000`, `TEST_SEED=5000`) inside `dataset/data/e3_v1_synthetic/`.
  - `_allocate_stage3_group_plan()` & `run_dataset_quality_and_privacy_checks()` — builds `1,300` groups (`2,600` images) split `70%` train / `15%` val / `15%` test with held-out templates (`tmpl_icse10_val`, `tmpl_univ_arts_val`, `tmpl_state12_test`, `tmpl_coll_auto_test`), verifies `PIL.Image.verify()`, SHA-256 uniqueness, `pHash`/`dHash`, labels, and zero leakage.
- **Outputs:** `dataset/metadata_stage3.csv`, `dataset/data/**`, `reports/phase2_dataset_quality_report.json` & `.md`.

## Stage 3 — Preprocessing & Feature Extraction

- **Files:** [preprocessing/normalize.py](../experiments/stage3_marksheet_model/preprocessing/normalize.py), [features/forensic_features.py](../experiments/stage3_marksheet_model/features/forensic_features.py), [features/extract_features_batch.py](../experiments/stage3_marksheet_model/features/extract_features_batch.py)
- **Key Functions:**
  - `load_normalized_rgb_and_gray(image_path, target_width=1000)` — EXIF-transposed RGB + aspect-preserving resize to 1000 px wide + grayscale conversion.
  - `extract_dynamic_text_boxes(gray, min_conf=25.0)` — `0.65x` scaled Tesseract `--psm 6` box extraction mapped back to full 1000 px coordinates (with morphological connected-component fallback if `< 6` OCR boxes).
  - `extract_stage3_forensic_features(image_path)` — computes **104 strictly finite features** (`FEATURE_GROUPS`) with zero hardcoded template boxes:
    - `global` (`7`): blur Laplacian variance, Gaussian & HF MAD noise, edge density, contrast, OCR mean conf & token count.
    - `ela` (`18`): `32x32`, `24x24`, `16x16` Y/CrCb ELA ratios, z-scores, 4-neighbor grid jumps (`Q=90, 75`), top-5 spatial compactness.
    - `patch_grid` (`18`): non-overlapping `24x24` interior tiles with smooth illumination subtraction (`121x121`), paper-masked grain, chroma residuals, edge-normalized ink sharpness, and neighbor jumps.
    - `ocr_numeric_tokens` (`22`): `7x7` dilated ink-halo-excluded token noise/background/ELA, `log(1 + ink_sharp)`, Sobel gradient contrast ratios, vertical same-column (`x0` within 35 px) peer z-scores, and ink-weighted sub-pixel row alignment residuals.
    - `ring_and_alignment` (`33` features across `ocr_numeric_tokens` + `ring_and_alignment`): expanded `+10 px` patch vs `10..22 px` outer paper ring comparisons, seam gradients, and horizontal row centroid/height alignment residuals.
    - `frequency_jpeg` (`6`): `8x8` JPEG blockiness ratio, tile variance/z-scores, and 2D FFT high-frequency energy ratios.
- **Outputs:** `features/stage3_features.csv` (`2,600` rows x `104` feature columns + metadata, zero `NaN`).

## Stage 4 — Model Training & Validation-Only Selection

- **File:** [training/train_compare.py](../experiments/stage3_marksheet_model/training/train_compare.py)
- **Key Functions:** `verify_split_integrity()`, `_candidate_specs()`, `train_and_compare_models()`
- **Leakage Verification:**
  - Confirmed `0` `document_group_id` overlaps across splits.
  - Verified `StandardScaler` parameters (`mean_`, `scale_`) match `split == 'train'` exclusively (`max |diff| = 0.0`).
  - Compares `8` model architectures (`LogisticRegression`, `SVM_RBF`, `RandomForest`, `ExtraTrees`, `HistGradientBoosting`, `GradientBoosting`, `MLPClassifier`, `VotingClassifier`) across `forensic_no_global_97` (excludes all 7 global features) and `all_104`.
  - Hyperparameters and decision thresholds (`0.35..0.65`) are tuned **strictly on `validation`**, using a composite rank weighting overall validation F1 (`0.50`), unseen-template validation F1 (`0.40`), and validation ROC-AUC (`0.10`).
- **Selected Bundle:** `stage3_selected_best_model.joblib` (`Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(C=0.5, max_iter=3000, random_state=42))])`, `97` features, threshold `0.35`, SHA-256 `6f06ce73c54e89108c9fd4708b8ddd12aa34e0d38d5ba3187bc2dee85e2118d1`).

## Stage 5 — Independent Test, Robustness & Prediction Trace

- **Evaluation & Robustness:** [evaluation/evaluate_stage3.py](../experiments/stage3_marksheet_model/evaluation/evaluate_stage3.py), [evaluation/robustness.py](../experiments/stage3_marksheet_model/evaluation/robustness.py)
- **Standalone Inference:** [predict_experimental.py](../experiments/stage3_marksheet_model/predict_experimental.py) -> `predict_stage3_marksheet(image_path, model_path)`:
  1. Validates file existence, extension (`.jpg`, `.jpeg`, `.png`), and model bundle schema (`_validate_stage3_bundle()`).
  2. Extracts `104` features via `extract_stage3_forensic_features()`, selects the `97` model features in exact `bundle["feature_names"]` order (`missing == 0`).
  3. Runs `bundle["model"].predict_proba(x)[0, 1]` -> **uncalibrated logistic regression probability score `P(y=1 | x)`** (`sigmoid(w^T z + b) == predict_proba` to 6 decimals; empirical probability calibration has not been tested), scaled as `risk_score_pct`.
  4. Applies quality floor (`blur_laplacian_var < 5.0` or `ocr_mean_conf < 40.0` -> `Inconclusive`, `0` test samples triggered) and decision threshold `0.35` (`Suspicious` if `P >= 0.35`, else `Genuine-looking`). `Suspicious` is an automated screening indicator for human review, not proof of tampering.
- **Diagnostic Trace of `S3_TMPL_STATE12_TEST_1081_G.jpg` (`44.05%` `Suspicious`):**
  - Exact model output: `logit = -0.239162`, `P(y=1 | x) = 0.440493` (`44.05%`).
  - Why flagged `Suspicious`: Because validation F1 optimization tuned the operating threshold down from `0.50` to `0.35`, `44.05%` (which would be `Genuine-looking` at `0.50`) falls inside the `[0.35, 0.50)` borderline band. Top positive logit drivers on this genuine sheet were `p24_paper_noise_min_neg_z` (`+1.0292`), `ela90_b24_neighbor_max_z` (`+0.5873`), `p24_chroma_resid_p99_abs_z` (`+0.5117`), `num_tok_grad_ratio_min_z` (`+0.5082`), and `num_ring_bg_delta_max_z` (`+0.4695`), partly offset by `p24_ink_sharp_norm_max_z` (`-1.6382`).


> **Compact Submission Package Note:** `metadata_stage3.csv` (`2,600` rows) and `stage3_features.csv` (`2,600 x 104`) describe the full synthetic Stage 3 study, while `dataset/data/` inside this compact archive ships only `9` representative synthetic test images (requiring regeneration via `build_dataset` to re-run `evaluate_stage3` or `robustness`).

# EduDoc E3 — Stage 3 Marksheet-Only Experimental Report

## 0. Preserved Pre-Stage-3 Baseline State (Stage 2.2)

- **Stage 2.2 Infrastructure Repairs:** H1 (frozen `train`/`validation`/`test` `eval_protocol` consistency + duplicate-index isolation), H2 (path containment & traversal protection + mandatory `eval_protocol` / `rendered_path` column checks), and H3 (strict prediction status & authenticity validation) preserved cleanly.
- **Stage 2.2 Verification Baseline:** `42` existing unit tests passing, compilation clean (`0` errors). *(Known Windows sandbox limitation preserved in documentation: symlink-escape testing fell back to mocked `Path.resolve` due to Windows client privilege `OSError`; concurrent `%TEMP%` writes from overlapping sandbox commands can race `test_end_to_end_upload_genuine_manipulated_and_blurry` unless run sequentially.)*
- **Untouched Production E3 v1 Artifacts:**
  - `models/screening_model.joblib` SHA-256: `cc1ca4111b165cb21bdcad1835d45367bc8d10bc5870c93e69379d81e05ac328`
  - `models/backups/screening_model_e3_v1.joblib.bak` SHA-256: `cc1ca4111b165cb21bdcad1835d45367bc8d10bc5870c93e69379d81e05ac328`
  - `MAX_SUPPORT_DISTANCE = 8.0` (`src/prediction/predict.py`)
  - `data/v2/` remains empty (only `.gitkeep` placeholders and `metadata_v2.template.csv`).
- **Full Pre-Stage-3 External Backup:** `C:\Users\VICTUS\.gemini\antigravity\scratch\AI-Fake-Document-Screening-System-main_BACKUP_pre_stage3` (`157` files matched, `0` SHA-256 mismatches).

---

## 1. Dataset Size, Class Balance & Source Breakdown (Marksheets Only)

- **Total Usable Marksheet Images:** `2,600` (`1,300` unique `document_group_id` pairs)
- **Genuine / Manipulated Distribution:** `1,300` Genuine (`0`, `50.0%`) / `1,300` Manipulated (`1`, `50.0%`)
- **Public Source Audit & Exclusion:** Public datasets searched (`CASIA`, `NIST16`, `DeFacto`, `Find-It-Again` receipts, `Roboflow marksheet-detection` 90 unverified OCR box images, `Kaggle students-marksheet-dataset` tabular CSV). All public candidates were excluded for violating the marksheets-only rule or lacking verified genuine-vs-tampered labels / PII clearance (`reports/phase1_source_audit.md`).
- **Included Controlled Synthetic Sources (explicitly labeled `synthetic`):**
  1. `stage3_synthetic_indian_marksheets`: `2,400` images (`1,200` genuine / `1,200` manipulated) across `12` distinct institutional templates spanning `class10_board` (`606`), `class12_board` (`596`), `college_result` (`592`), and `university_semester` (`606`) + `6` forgery mechanisms (`200` each: `retype_patch`, `copy_move_patch`, `resample_jpeg_patch`, `erase_and_overwrite`, `brightness_contrast_splice`, `local_sharpen_or_blur_tamper`).
  2. `e3_v1_synthetic`: `200` reproduced E3 v1 Northfield University `university_semester` images (`100` genuine / `100` manipulated: `30` `e3v1_retype`, `30` `e3v1_paste`, `40` `e3v1_resample`).

## 2. Dataset Quality & Split Verification

- **QA Results (`phase2_dataset_quality_report.json`):** `0` corrupt images, `0` exact SHA-256 duplicates, `0` non-marksheet document types, `0` leaked PII columns, `0` group split leaks. Tight cross-group perceptual matches (`pHash <= 4 & dHash <= 4`) count = `12,832` (confirming same-template distinct student marksheets must not be auto-merged by global perceptual hashes).
- **Group-Aware Splits (70% / 15% / 15%):**
  - `train`: `1,820` images (`910` groups: `850` `familiar_train` + `60` `e3v1_train`; `910` G / `910` M)
  - `validation`: `390` images (`195` groups: `65` `familiar_val` + `130` `unseen_val_template`; `195` G / `195` M)
  - `test`: `390` images (`195` groups: `35` `familiar_test` + `120` `unseen_test_template` + `40` `e3v1_unseen_resample`; `195` G / `195` M)

## 3. Model Selection & Independent Test Evaluation

All 8 model architectures (`LogisticRegression`, `RandomForest`, `ExtraTrees`, `SVM_RBF`, `HistGradientBoosting`, `GradientBoosting`, `MLPClassifier`, `VotingClassifier`) were trained on `train` across two layout-agnostic forensic feature sets (`forensic_no_global_97` and `all_104`, zero hardcoded coordinates) and tuned strictly on `validation`.

- **Selected Experimental Model (Validation Winner):** `logistic_regression` on `forensic_no_global_97` (`C=0.5`, threshold `0.35`, `val_acc=0.8462`, `val_prec=0.8497`, `val_rec=0.8410`, `val_f1=0.8454`, `val_unseen_acc=0.8500`, `val_unseen_f1=0.8471`).
- **Selected Model Artifact:** `experiments/stage3_marksheet_model/models/stage3_selected_best_model.joblib`
- **SHA-256:** `6f06ce73c54e89108c9fd4708b8ddd12aa34e0d38d5ba3187bc2dee85e2118d1`

### Independent Held-Out Test Metrics (`390` Images)

- **Overall (`n=390`):** Accuracy **`0.8615`**, Precision **`0.8310`**, Recall **`0.9077`**, F1 **`0.8676`**, FPR `0.1846`, FNR `0.0923`, ROC-AUC **`0.9425`**, Confusion Matrix `TN=159, FP=36, FN=18, TP=177`
- **By Cohort:**
  - `e3v1_unseen_resample` (`n=80`): Accuracy `0.9750`, Precision `0.9524`, Recall `1.0000`, F1 `0.9756`, ROC-AUC `1.0000` (`TN=38, FP=2, FN=0, TP=40`)
  - `unseen_test_template` (`n=240`, held-out boards/colleges): Accuracy `0.8417`, Precision `0.7929`, Recall `0.9250`, F1 `0.8538`, ROC-AUC `0.9405` (`TN=91, FP=29, FN=9, TP=111`)
  - `familiar_test` (`n=70`): Accuracy `0.8000`, Precision `0.8387`, Recall `0.7429`, F1 `0.7879`, ROC-AUC `0.8669` (`TN=30, FP=5, FN=9, TP=26`)
- **Detection Rate by Manipulation Type (`test`):**
  - `e3v1_resample`: `1.0000` (`40/40`) | `erase_and_overwrite`: `1.0000` (`26/26`) | `resample_jpeg_patch`: `1.0000` (`25/25`)
  - `local_sharpen_or_blur_tamper`: `0.9615` (`25/26`) | `brightness_contrast_splice`: `0.8462` (`22/26`)
  - `retype_patch`: `0.7692` (`20/26`) | `copy_move_patch`: `0.7308` (`19/26`) | `none` (specificity): `0.8154` (`159/195`)

### Side-by-Side Comparison: E3 v1 Production vs Stage 3 Selected Model

| Test Slice | E3 v1 Coverage | E3 v1 Decisive F1 | Stage 3 Coverage | Stage 3 Accuracy | Stage 3 Precision | Stage 3 Recall | Stage 3 F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `overall_test_all_390` | `19.74%` (`313` Inconclusive) | `0.8919` (`36/3/5/33`) | `100.0%` | `0.8615` | `0.8310` | `0.9077` | `0.8676` |
| `e3v1_unseen_resample_80` | `96.25%` (`3` Inconclusive) | `0.8919` (`36/3/5/33`) | `100.0%` | `0.9750` | `0.9524` | `1.0000` | `0.9756` |
| `unseen_test_template_240` | `0.00%` (`240` Inconclusive) | `N/A` | `100.0%` | `0.8417` | `0.7929` | `0.9250` | `0.8538` |
| `familiar_test_70` | `0.00%` (`70` Inconclusive) | `N/A` | `100.0%` | `0.8000` | `0.8387` | `0.7429` | `0.7879` |

*(Additional model benchmarks on identical test split recorded in `phase4_test_model_comparison.csv`: e.g. `hist_gradient_boosting (all_104)` reached `0.8923` test accuracy / `0.9091` precision / `0.8718` recall / `0.9494` ROC-AUC, while `soft_voting_ensemble (forensic_no_global_97)` reached `0.8821` accuracy / `0.8974` recall / `0.8706` precision — kept unchosen after validation selection to uphold zero test-set leakage.)*

## 4. Robustness Evaluation (`phase5_robustness_results.csv`, 120 Held-Out Test Pairs per Condition)

- `rotation_2deg`: Acc `0.8667`, Prec `0.8793`, Rec `0.8500`, Genuine FPR `0.1167`
- `resize_1400`: Acc `0.8417`, Prec `0.8361`, Rec `0.8500`, Genuine FPR `0.1667`
- `resize_750`: Acc `0.8167`, Prec `0.7879`, Rec `0.8667`, Genuine FPR `0.2333`
- `scan_noise`: Acc `0.8333`, Prec `0.8704`, Rec `0.7833`, Genuine FPR `0.1167`
- `photocopy_degrade`: Acc `0.8000`, Prec `0.9286`, Rec `0.6500`, Genuine FPR `0.0500`
- `jpeg_q50`: Acc `0.7750`, Prec `0.7143`, Rec `0.9167`, Genuine FPR `0.3667`

## 5. Known Limitations & Honest Assessment

1. **Synthetic Data Boundary:** All `2,600` images are synthetic; real-world smartphone captures, scanner hardware profiles, PDF rasterizations, and DigiLocker-rendered marksheets remain unvalidated until Stage 3+ permissioned real-world data collection.
2. **Targets vs Achieved:** Overall independent test **recall (`90.77%`)** exceeded the `>90%` goal (and unseen-template recall hit `92.50%`), while **accuracy (`86.15%`)** and **precision (`83.10%`)** remain below `>90%` primarily due to `18.46%` genuine FPR at threshold `0.35` and `73.08%` recall on matched-codec same-template `copy_move_patch` splices.
3. **Heavy Recompression & Photocopy Loss:** Heavy `Q=50` JPEG recompression elevates genuine FPR (`36.67%`), while aggressive grayscale photocopy degradation lowers recall (`65.00%`) by suppressing color/tint cues.
4. **Hardware / Package Scope:** Deep CNN/ViT transfer learning and external gradient boosting packages (`torch`, `torchvision`, `xgboost`, `lightgbm`, `catboost`) were not installed in the Python `3.13.15` CPU-only environment.

## 6. How to Run the Experimental Stage 3 Model

```powershell
# Single-image experimental marksheet screening (uses Stage 3 model only, leaves E3 v1 untouched)
python -m experiments.stage3_marksheet_model.predict_experimental --image path\to\marksheet.jpg
```

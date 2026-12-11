# Stage 3 Marksheet-Only Experimental Model — Integration Plan (Proposal Only)

> **Status:** Experimental evaluation complete (`experiments/stage3_marksheet_model/`). Production E3 v1 (`models/screening_model.joblib`, SHA-256 `cc1ca4111b165cb21bdcad1835d45367bc8d10bc5870c93e69379d81e05ac328`, `MAX_SUPPORT_DISTANCE = 8.0`) remains untouched and live.

## 1. Why Stage 3 Is Ready Only as a Shadow / Opt-In Experimental Evaluator (Not Automatic Live Replacement)

- **Strengths Proven vs E3 v1:**
  - Generalizes across unseen Indian Class 10, Class 12, University Semester, and Autonomous College layouts (`100%` coverage vs `0.0%` E3 v1 coverage on non-Northfield layouts; `92.5%` unseen-template recall and `0.9405` ROC-AUC).
  - Outperforms E3 v1 even on E3 v1's own held-out `resample` benchmark (`97.50%` accuracy, `100.0%` recall, `0.9756` F1, `1.0000` ROC-AUC vs E3 v1's `96.25%` coverage and `0.8919` decisive F1).
- **Gaps Requiring Real-World Calibration Before Production Cutover:**
  - All `2,600` images in Stage 3 are synthetic; real university/board mobile scans and DigiLocker PDFs have not yet been collected into `data/v2/` or calibrated.
  - Genuine false-positive rate (`18.46%` overall at threshold `0.35`, tuned to maximize validation F1/recall) and `copy_move_patch` recall (`73.08%`) indicate that threshold calibration / precision-focused ensemble (e.g. `hist_gradient_boosting` or `soft_voting_ensemble`) plus permissioned real-world data are needed before replacing E3 v1.

## 2. Recommended Staged Integration Path (Requires User Approval & Permissioned Real Data)

1. **Phase A — Shadow Mode Inference (`src/prediction/shadow_v3.py`, optional):**
   - Run `predict_stage3_marksheet()` asynchronously or behind a feature flag alongside `predict_image()` on uploaded images/rendered PDF pages.
   - Log shadow risk scores without altering user-facing E3 v1 screening responses.
2. **Phase B — Permissioned Real-World Data Calibration (Stage 3 -> E3 v2 `data/v2/`):**
   - Collect permissioned real marksheets (Class 10/12/University/College) and controlled manipulated twins under the Stage 2.2 validated schema (`src/v2/dataset/ingest_manifest.py`, `split_dataset.py`).
   - Re-evaluate both `logistic_regression (forensic_no_global_97)` and `hist_gradient_boosting` / `soft_voting_ensemble` across the 4 E3 v2 evaluation protocols (`familiar_institution_unseen_group`, `unseen_template`, `unseen_institution`, `external_real_world`).
3. **Phase C — Calibrated Threshold & OOD Gate Design:**
   - Replace E3 v1's fixed template support-distance gate (`MAX_SUPPORT_DISTANCE = 8.0` on fixed coordinates) with a domain-appropriate quality + feature-distribution OOD gate (`blur_laplacian_var`, `ocr_mean_conf`, `ocr_word_count`, Mahalanobis/quantile distance on `forensic_no_global_97`).
   - Introduce two-band decision thresholds (`Genuine-looking`, `Inconclusive` borderline band for manual review, `Suspicious`) to reduce false positives while preserving `>90%` manipulated recall.
4. **Phase D — Controlled Cutover & Rollback Readiness:**
   - Keep `models/backups/screening_model_e3_v1.joblib.bak` and an explicit model-version selector (`EDUDOC_MODEL_VERSION=e3_v1|v2_stage3`) so rollback to E3 v1 is instant via config.

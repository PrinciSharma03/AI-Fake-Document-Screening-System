# Stage 3 now powers the EduDoc web app

**What changed**
- `src/prediction/predict.py`: `predict_image()` now dispatches on `EDUDOC_MODEL_VERSION` (`stage3` default, `e3_v1` rollback). The original pipeline is kept as `predict_image_e3_v1()`, unchanged.
- `src/prediction/stage3_adapter.py` (new): wraps `predict_stage3_marksheet()` and returns the result shape the Flask templates expect.
- `app.py`: exposes `model_version` to templates. Templates (index, how_it_works, about, result) show model-specific wording and thresholds.
- `tests/test_stage3_app_integration.py` (new): 6 tests. `tests/test_screening_pipeline.py` is pinned to `e3_v1` so it still tests the original model.

**Deviation from `integration_plan.md`:** that plan recommended shadow mode first, then real-data calibration, a Stage 3 OOD gate, and two-band thresholds. None of those were done; Stage 3 went live directly at the request of the team.

**Known consequences**
- 18.46% false-positive rate on genuine synthetic test documents (36.67% under Q=50 JPEG recompression); copy-move recall 73.08%.
- No template-OOD gate. Stage 3 returns a verdict on any layout; E3 v1 returned Inconclusive on 100% of non-Northfield test images.
- Quality gate is Stage 3's own (blur < 5.0 or OCR conf < 40 -> Inconclusive).
- Scores are uncalibrated logistic probabilities; 35% threshold was tuned on synthetic validation data.
- No real-world validation for either model.

**Rollback:** `set EDUDOC_MODEL_VERSION=e3_v1` (Windows) / `export EDUDOC_MODEL_VERSION=e3_v1`, then restart the app.

**Test status:** the 6 new tests pass. Two tests in `test_screening_pipeline.py` (E3 v1 genuine-sample checks) fail both before and after this change in the build environment used here (E3 v1 scored the generated genuine sample 57.5% > 50%); re-run them on your machine.

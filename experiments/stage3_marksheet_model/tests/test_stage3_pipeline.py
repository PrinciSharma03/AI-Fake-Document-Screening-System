"""Regression & verification tests for Stage 3 experimental marksheet pipeline."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.stage3_marksheet_model.config import (
    ALLOWED_DOCUMENT_TYPES,
    MANIFEST_PATH,
    MODELS_DIR,
    REPORTS_DIR,
    TEMPLATE_BY_ID,
)
from experiments.stage3_marksheet_model.dataset.marksheet_generator import (
    apply_capture_simulation,
    apply_controlled_tampering,
    generate_student_record,
    render_clean_marksheet,
    sample_capture_params,
)
from experiments.stage3_marksheet_model.features.forensic_features import (
    ALL_STAGE3_FEATURES,
    extract_stage3_forensic_features,
)
from experiments.stage3_marksheet_model.predict_experimental import predict_stage3_marksheet
from src.prediction.predict import MAX_SUPPORT_DISTANCE


class Stage3PipelineTests(unittest.TestCase):
    def test_e3_v1_production_artifacts_untouched(self):
        model_sha = hashlib.sha256((REPO_ROOT / "models" / "screening_model.joblib").read_bytes()).hexdigest()
        backup_sha = hashlib.sha256((REPO_ROOT / "models" / "backups" / "screening_model_e3_v1.joblib.bak").read_bytes()).hexdigest()
        self.assertEqual(model_sha, "cc1ca4111b165cb21bdcad1835d45367bc8d10bc5870c93e69379d81e05ac328")
        self.assertEqual(backup_sha, model_sha)
        self.assertEqual(MAX_SUPPORT_DISTANCE, 8.0)

    def test_forensic_feature_extraction_is_layout_agnostic_and_finite(self):
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as tmp:
            for tid in ("tmpl_cbse10_a", "tmpl_state12_test"):
                spec = TEMPLATE_BY_ID[tid]
                rec = generate_student_record(spec, rng)
                clean_img, boxes = render_clean_marksheet(spec, rec, rng)
                params = sample_capture_params(rng)
                gen_rgb = apply_capture_simulation(np.array(clean_img), params, rng)
                tam_rgb, _ = apply_controlled_tampering(gen_rgb, boxes, "resample_jpeg_patch", params, rng)

                gp = Path(tmp) / f"{tid}_g.jpg"
                tp = Path(tmp) / f"{tid}_t.jpg"
                from PIL import Image
                Image.fromarray(gen_rgb).save(gp, quality=85)
                Image.fromarray(tam_rgb).save(tp, quality=85)

                fg = extract_stage3_forensic_features(gp)
                ft = extract_stage3_forensic_features(tp)
                self.assertEqual(set(fg.keys()), set(ALL_STAGE3_FEATURES))
                self.assertEqual(set(ft.keys()), set(ALL_STAGE3_FEATURES))
                self.assertTrue(all(np.isfinite(float(v)) for v in fg.values()))
                self.assertTrue(all(np.isfinite(float(v)) for v in ft.values()))

    def test_stage3_manifest_splits_leakage_and_marksheets_only(self):
        if not MANIFEST_PATH.is_file():
            self.skipTest("Stage 3 manifest not generated yet.")
        df = pd.read_csv(MANIFEST_PATH)
        self.assertGreaterEqual(len(df), 2000)
        self.assertTrue(set(df["document_type"]).issubset(set(ALLOWED_DOCUMENT_TYPES)))
        self.assertEqual(set(df["authenticity_label"]), {0, 1})
        self.assertEqual(int(df["sha256"].duplicated().sum()), 0)
        self.assertEqual(int((df.groupby("document_group_id")["split"].nunique() > 1).sum()), 0)

        tv_tmpls = set(df[df["split"].isin(["train", "validation"])]["template_id"])
        unseen_test_tmpls = set(df[df["eval_cohort"] == "unseen_test_template"]["template_id"])
        self.assertEqual(tv_tmpls & unseen_test_tmpls, set())

    def test_selected_experimental_model_inference(self):
        model_p = MODELS_DIR / "stage3_selected_best_model.joblib"
        if not model_p.is_file() or not MANIFEST_PATH.is_file():
            self.skipTest("Stage 3 trained model or manifest not present yet.")
        df = pd.read_csv(MANIFEST_PATH)
        sample_row = df[df["split"] == "test"].iloc[0]
        res = predict_stage3_marksheet(REPO_ROOT / str(sample_row["image_path"]), model_p)
        self.assertIn(res["status"], {"Genuine-looking", "Suspicious", "Inconclusive"})
        self.assertTrue(0.0 <= res["risk_score_pct"] <= 100.0)
        self.assertIn("reasons", res)

        # Reject missing file or unsupported extension cleanly
        with self.assertRaises(FileNotFoundError):
            predict_stage3_marksheet(REPO_ROOT / "nonexistent_marksheet.jpg", model_p)
        with tempfile.TemporaryDirectory() as tmp:
            bad_pdf = Path(tmp) / "doc.pdf"
            bad_pdf.write_bytes(b"%PDF-1.4\n")
            with self.assertRaises(ValueError):
                predict_stage3_marksheet(bad_pdf, model_p)


if __name__ == "__main__":
    unittest.main()

"""Tests for Stage 3 powering the Flask app (default model) and the E3 v1 rollback switch."""
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import app as flask_app
from src.prediction import predict as predict_module

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "experiments/stage3_marksheet_model/dataset/data"
GENUINE = SAMPLES / "e3_v1_synthetic/test/E3V1_TEST_002_genuine.jpg"
MANIP = SAMPLES / "e3_v1_synthetic/test/E3V1_TEST_002_manip.jpg"
OTHER_TEMPLATE = SAMPLES / "synthetic_indian_marksheets/test/tmpl_coll_auto_test/S3_TMPL_COLL_AUTO_TEST_1141_M.jpg"


class Stage3AppTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"EDUDOC_MODEL_VERSION": "stage3"})
        self.env.start()
        self.client = flask_app.app.test_client()

    def tearDown(self):
        self.env.stop()

    def test_default_is_stage3(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("EDUDOC_MODEL_VERSION", None)
            self.assertEqual(predict_module.get_model_version(), "stage3")

    def test_invalid_version_rejected(self):
        with patch.dict(os.environ, {"EDUDOC_MODEL_VERSION": "bogus"}):
            with self.assertRaises(RuntimeError):
                predict_module.get_model_version()

    def test_predict_image_uses_stage3_and_app_shape(self):
        res = predict_module.predict_image(GENUINE)
        self.assertEqual(res["model_version"], "stage3")
        self.assertEqual(res["status"], "Genuine-looking")
        self.assertTrue(res["score_reliable"])
        self.assertLess(res["risk_score"], 35.0)
        self.assertIsNone(res["quality"]["ood_triggered"])
        self.assertIsNotNone(res["quality"]["contrast"])
        self.assertIsNotNone(res["quality"]["noise_level"])
        for key in ("ocr_confidence", "blur_score", "ocr_passed", "blur_passed"):
            self.assertIn(key, res["quality"])

    def test_manipulated_and_other_template_flagged(self):
        self.assertEqual(predict_module.predict_image(MANIP)["status"], "Suspicious")
        # Stage 3 scores templates E3 v1 cannot handle
        self.assertEqual(predict_module.predict_image(OTHER_TEMPLATE)["status"], "Suspicious")

    def test_upload_route_renders_stage3_report(self):
        with open(MANIP, "rb") as f:
            resp = self.client.post("/predict", data={"file": (f, MANIP.name)},
                                    content_type="multipart/form-data")
        html = resp.get_data(as_text=True)
        self.assertEqual(resp.status_code, 200)
        self.assertIn("Screening report", html)
        self.assertIn("Suspicious", html)
        self.assertIn("Unavailable", html)  # OOD card must not claim a template check
        self.assertNotIn("Within template", html)

    def test_rollback_to_e3_v1(self):
        with patch.dict(os.environ, {"EDUDOC_MODEL_VERSION": "e3_v1"}):
            res = predict_module.predict_image(OTHER_TEMPLATE)
            self.assertEqual(res["model_version"], "e3_v1")
            self.assertEqual(res["status"], "Inconclusive")


if __name__ == "__main__":
    unittest.main()

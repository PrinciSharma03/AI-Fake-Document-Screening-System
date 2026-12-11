import io
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import app as flask_app
from src.data_processing.e3_generate import edit_resample, edit_retype, scan, scan_params
from src.data_processing.generate_marksheets import draw_marksheet, random_values
from src.feature_extraction.feature_extraction import configure_tesseract, extract_features
from src.prediction import predict as predict_module


class ScreeningPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._prev_model_version = os.environ.get("EDUDOC_MODEL_VERSION")
        os.environ["EDUDOC_MODEL_VERSION"] = "e3_v1"  # these tests cover the original E3 v1 model
        cls.client = flask_app.app.test_client()
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.tmp_path = Path(cls.temp_dir.name)

        random.seed(42)
        rng = np.random.default_rng(42)
        values = random_values()
        page = np.array(draw_marksheet(values))
        params = scan_params(rng)
        scanned_rgb = scan(page, params, rng)

        cls.genuine_jpg = cls.tmp_path / "genuine_sample.jpg"
        cv2.imwrite(
            str(cls.genuine_jpg),
            cv2.cvtColor(scanned_rgb, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 85],
        )

        manipulated_rgb = edit_retype(
            scanned_rgb, "marks_1", "95", rng, params["noise"]
        )
        cls.manipulated_jpg = cls.tmp_path / "manipulated_sample.jpg"
        cv2.imwrite(
            str(cls.manipulated_jpg),
            cv2.cvtColor(manipulated_rgb, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 85],
        )

        resample_rgb = edit_resample(scanned_rgb, "marks_1", "95", rng)
        cls.resample_jpg = cls.tmp_path / "resample_sample.jpg"
        cv2.imwrite(
            str(cls.resample_jpg),
            cv2.cvtColor(resample_rgb, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 85],
        )

        # Shifted marksheet simulates a different-margin / misaligned document
        shift_mat = np.float32([[1, 0, 30], [0, 1, 30]])
        shifted_rgb = cv2.warpAffine(
            scanned_rgb, shift_mat, (1000, 1300), borderValue=(248, 248, 244)
        )
        cls.shifted_jpg = cls.tmp_path / "shifted_sample.jpg"
        cv2.imwrite(
            str(cls.shifted_jpg),
            cv2.cvtColor(shifted_rgb, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 85],
        )

        # Unscanned digital PNG (E0-E2 style, outside E3 scanned distribution)
        cls.unscanned_png = cls.tmp_path / "unscanned_e0.png"
        draw_marksheet(values).save(cls.unscanned_png)

        # Heavy blur triggers Inconclusive via MIN_BLUR_SCORE / MIN_OCR_CONFIDENCE
        blurry_rgb = cv2.GaussianBlur(scanned_rgb, (0, 0), 6.0)
        cls.blurry_png = cls.tmp_path / "blurry_sample.png"
        cv2.imwrite(
            str(cls.blurry_png),
            cv2.cvtColor(blurry_rgb, cv2.COLOR_RGB2BGR),
        )

        # Landscape image whose scaled height (600) is smaller than max region y1 (954)
        landscape = np.full((600, 1000, 3), 245, dtype=np.uint8)
        cls.landscape_png = cls.tmp_path / "landscape.png"
        cv2.imwrite(str(cls.landscape_png), landscape)

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()
        if cls._prev_model_version is None:
            os.environ.pop("EDUDOC_MODEL_VERSION", None)
        else:
            os.environ["EDUDOC_MODEL_VERSION"] = cls._prev_model_version

    def test_model_bundle_loaded_and_valid(self):
        bundle = predict_module._load_bundle()
        self.assertIsInstance(bundle, dict)
        self.assertIn("model", bundle)
        self.assertIn("feature_names", bundle)
        self.assertEqual(len(bundle["feature_names"]), 40)
        self.assertIn(1, list(bundle["model"].classes_))

    def test_validate_bundle_rejects_bare_estimator_and_missing_keys(self):
        with self.assertRaises(ValueError):
            predict_module._validate_bundle("not_a_dict")
        with self.assertRaises(ValueError):
            predict_module._validate_bundle({"model": object()})

    def test_tesseract_invalid_env_raises_clear_error(self):
        with patch.dict(os.environ, {"TESSERACT_CMD": r"C:\nonexistent\tesseract.exe"}):
            with self.assertRaises(RuntimeError) as ctx:
                configure_tesseract()
            self.assertIn("Tesseract", str(ctx.exception))

    def test_feature_extraction_and_prediction_85_to_40_features(self):
        feats = predict_module.extract_prediction_features(self.genuine_jpg)
        self.assertEqual(len(feats), 85)
        self.assertTrue(all(np.isfinite(float(v)) for v in feats.values()))

        genuine_res = predict_module.predict_image(self.genuine_jpg)
        self.assertEqual(genuine_res["status"], "Genuine-looking")
        self.assertEqual(len(genuine_res["features"]), 40)
        self.assertTrue(genuine_res["score_reliable"])
        self.assertLess(genuine_res["risk_score"], 50.0)

        manip_res = predict_module.predict_image(self.manipulated_jpg)
        self.assertEqual(manip_res["status"], "Suspicious")
        self.assertTrue(manip_res["score_reliable"])
        self.assertGreaterEqual(manip_res["risk_score"], 50.0)

        resample_res = predict_module.predict_image(self.resample_jpg)
        self.assertEqual(resample_res["status"], "Suspicious")
        self.assertTrue(resample_res["score_reliable"])
        self.assertGreaterEqual(resample_res["risk_score"], 50.0)

        shifted_res = predict_module.predict_image(self.shifted_jpg)
        self.assertEqual(shifted_res["status"], "Inconclusive")
        self.assertFalse(shifted_res["score_reliable"])

        unscanned_res = predict_module.predict_image(self.unscanned_png)
        self.assertEqual(unscanned_res["status"], "Inconclusive")
        self.assertFalse(unscanned_res["score_reliable"])

        blurry_res = predict_module.predict_image(self.blurry_png)
        self.assertEqual(blurry_res["status"], "Inconclusive")
        self.assertFalse(blurry_res["score_reliable"])

    def test_homepage_loads_and_posts_to_predict(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn('action="/predict"', html)
        self.assertNotIn('action="/upload"', html)
        self.assertEqual(html.count('id="file-message"'), 1)

    def test_upload_validation_rejects_bad_inputs(self):
        # Missing file
        resp = self.client.post("/predict", data={})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("No file selected.", resp.get_data(as_text=True))

        # Unsupported extension
        resp = self.client.post(
            "/predict",
            data={"file": (io.BytesIO(b"hello"), "notes.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Unsupported file extension", resp.get_data(as_text=True))

        # Empty file
        resp = self.client.post(
            "/predict",
            data={"file": (io.BytesIO(b""), "empty.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("empty", resp.get_data(as_text=True))

        # Corrupt image
        resp = self.client.post(
            "/predict",
            data={"file": (io.BytesIO(b"not-an-image"), "corrupt.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("not a valid or readable image", resp.get_data(as_text=True))

        # Exceeding 5 MB limit
        oversized = io.BytesIO(b"0" * (5 * 1024 * 1024 + 1024))
        resp = self.client.post(
            "/predict",
            data={"file": (oversized, "big.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 413)
        self.assertIn("5 MB", resp.get_data(as_text=True))

    def test_unsupported_dimensions_and_temp_cleanup_on_failure(self):
        before = set(os.listdir(tempfile.gettempdir()))
        with open(self.landscape_png, "rb") as f:
            resp = self.client.post(
                "/predict",
                data={"file": (f, "landscape.png")},
                content_type="multipart/form-data",
            )
        after = set(os.listdir(tempfile.gettempdir()))
        self.assertEqual(resp.status_code, 400)
        html = resp.get_data(as_text=True)
        self.assertIn("portrait marksheet", html)
        self.assertNotIn("Traceback", html)
        self.assertEqual(before, after)

    def test_end_to_end_upload_genuine_manipulated_and_blurry(self):
        before = set(os.listdir(tempfile.gettempdir()))
        expected = [
            (self.genuine_jpg, "Genuine-looking"),
            (self.manipulated_jpg, "Suspicious"),
            (self.resample_jpg, "Suspicious"),
            (self.shifted_jpg, "Inconclusive"),
            (self.blurry_png, "Inconclusive"),
        ]
        for path, expected_status in expected:
            with open(path, "rb") as f:
                resp = self.client.post(
                    "/predict",
                    data={"file": (f, path.name)},
                    content_type="multipart/form-data",
                )
            self.assertEqual(resp.status_code, 200)
            html = resp.get_data(as_text=True)
            self.assertIn("Screening report", html)
            self.assertIn(path.name, html)
            self.assertIn(expected_status, html)
        after = set(os.listdir(tempfile.gettempdir()))
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()

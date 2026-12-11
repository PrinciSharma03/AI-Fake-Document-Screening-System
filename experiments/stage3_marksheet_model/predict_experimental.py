"""Standalone experimental inference script for the Stage 3 marksheet model.

Never touches production `models/screening_model.joblib` or live Flask endpoints.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.stage3_marksheet_model.config import MODELS_DIR
from experiments.stage3_marksheet_model.features.forensic_features import extract_stage3_forensic_features


DEFAULT_STAGE3_MODEL = MODELS_DIR / "stage3_selected_best_model.joblib"
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def _validate_stage3_bundle(bundle: object) -> dict[str, Any]:
    if not isinstance(bundle, dict) or "model" not in bundle or "feature_names" not in bundle:
        raise ValueError(
            "Invalid Stage 3 model artifact: expected a bundle dict containing 'model' and 'feature_names'."
        )
    feature_names = bundle["feature_names"]
    if not isinstance(feature_names, (list, tuple)) or not feature_names:
        raise ValueError("Invalid Stage 3 model artifact: 'feature_names' must be a non-empty sequence.")
    if not hasattr(bundle["model"], "predict_proba"):
        raise ValueError("Invalid Stage 3 model artifact: 'model' must support predict_proba().")
    return bundle


def predict_stage3_marksheet(image_path: str | Path, model_path: Path = DEFAULT_STAGE3_MODEL) -> dict[str, Any]:
    img_p = Path(image_path)
    if not img_p.is_file():
        raise FileNotFoundError(f"Marksheet image file not found: {img_p}")
    if img_p.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{img_p.suffix or '<none>'}'. Stage 3 experimental CLI supports JPG, JPEG, or PNG."
        )
    mdl_p = Path(model_path)
    if not mdl_p.is_file():
        raise FileNotFoundError(f"Stage 3 model artifact not found: {mdl_p}")

    bundle = _validate_stage3_bundle(joblib.load(mdl_p))
    feats = extract_stage3_forensic_features(img_p)
    feature_names = list(bundle["feature_names"])
    missing = [name for name in feature_names if name not in feats]
    if missing:
        raise ValueError(f"Extracted features missing required model inputs: {missing[:10]}")

    threshold = float(bundle.get("threshold", 0.5))
    x = np.asarray([[float(feats[name]) for name in feature_names]], dtype=np.float64)
    prob_manip = float(bundle["model"].predict_proba(x)[0, 1])
    risk_pct = round(prob_manip * 100.0, 2)

    # Preserve strict quality gating for severely unreadable inputs without forcing false binary certainty
    blur_val = float(feats.get("blur_laplacian_var", 0.0))
    ocr_conf = float(feats.get("ocr_mean_conf", 0.0))
    reasons: list[str] = []
    if blur_val < 5.0 or ocr_conf < 40.0:
        status = "Inconclusive"
        pred_label: int | None = None
        reasons.append(
            f"Image quality/OCR below screening floor (blur_laplacian_var={blur_val:.2f}, ocr_mean_conf={ocr_conf:.1f})."
        )
    elif prob_manip >= threshold:
        status = "Suspicious"
        pred_label = 1
        reasons.append(
            f"Posterior manipulation probability {risk_pct:.2f}% meets/exceeds validation-tuned threshold {threshold * 100:.1f}%."
        )
    else:
        status = "Genuine-looking"
        pred_label = 0
        reasons.append(
            f"Posterior manipulation probability {risk_pct:.2f}% is below validation-tuned threshold {threshold * 100:.1f}%."
        )

    return {
        "image_path": str(image_path),
        "model_name": bundle.get("model_name"),
        "feature_set": bundle.get("feature_set"),
        "status": status,
        "pred_label": pred_label,
        "risk_score_pct": risk_pct,
        "threshold": threshold,
        "score_type": "logistic_posterior_probability" if bundle.get("model_name") == "logistic_regression" else "model_predict_proba",
        "reasons": reasons,
        "quality": {
            "blur_laplacian_var": round(blur_val, 3),
            "ocr_mean_conf": round(ocr_conf, 2),
            # Reported for display only (not used for the decision); same definitions as the E3 quality card.
            "contrast_std": round(float(feats.get("contrast_std", 0.0)), 3),
            "noise_gaussian_std": round(float(feats.get("noise_gaussian_std", 0.0)), 3),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 3 experimental marksheet-tampering inference.")
    parser.add_argument("--image", required=True, help="Path to a marksheet image (JPG/PNG).")
    parser.add_argument("--model", default=str(DEFAULT_STAGE3_MODEL), help="Path to Stage 3 experimental .joblib bundle.")
    args = parser.parse_args()
    res = predict_stage3_marksheet(args.image, Path(args.model))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

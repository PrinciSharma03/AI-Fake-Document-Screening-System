"""Adapter that lets the Stage 3 marksheet model power the EduDoc web app.

Wraps experiments.stage3_marksheet_model.predict_experimental.predict_stage3_marksheet()
and returns the same result shape that app.py / templates/result.html expect
from src.prediction.predict.predict_image().

Notes:
- Stage 3 has NO template-OOD (support-distance) gate. ood_triggered / sv_distance are
  therefore reported as None so the UI shows "Unavailable" instead of a false "Supported".
- Quality gate is Stage 3's own (blur_laplacian_var < 5.0 or ocr_mean_conf < 40.0).
- Scores are uncalibrated logistic probabilities; threshold 0.35 was tuned on synthetic validation data.
"""

from pathlib import Path

from experiments.stage3_marksheet_model.predict_experimental import predict_stage3_marksheet

STAGE3_MIN_BLUR = 5.0
STAGE3_MIN_OCR = 40.0


def predict_image_stage3(image_path):
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    res = predict_stage3_marksheet(image_path)
    quality = res.get("quality") or {}
    blur = quality.get("blur_laplacian_var")
    ocr = quality.get("ocr_mean_conf")
    status = res["status"]
    reliable = status != "Inconclusive"

    reasons = list(res.get("reasons") or [])
    # Wording keys that templates/result.html already understands.
    if status == "Suspicious":
        reasons = [
            f"Model score is {res['risk_score_pct']:.1f}%, above the provisional "
            f"{res['threshold'] * 100:.0f}% threshold (Stage 3 forensic model)."
        ]
    elif status == "Genuine-looking":
        reasons = [
            f"Model score is {res['risk_score_pct']:.1f}%, below the provisional "
            f"{res['threshold'] * 100:.0f}% threshold (Stage 3 forensic model)."
        ]

    return {
        "status": status,
        "risk_score": round(float(res["risk_score_pct"]), 1),
        "score_reliable": reliable,
        "reasons": reasons,
        "model_version": "stage3",
        "threshold_pct": round(float(res["threshold"]) * 100.0, 1),
        "quality": {
            "ocr_confidence": round(float(ocr), 1) if ocr is not None else None,
            "blur_score": round(float(blur), 1) if blur is not None else None,
            "ocr_passed": bool(ocr >= STAGE3_MIN_OCR) if ocr is not None else None,
            "blur_passed": bool(blur >= STAGE3_MIN_BLUR) if blur is not None else None,
            "ocr_min": STAGE3_MIN_OCR,
            "blur_min": STAGE3_MIN_BLUR,
            "contrast": round(float(quality["contrast_std"]), 1) if quality.get("contrast_std") is not None else None,
            "noise_level": round(float(quality["noise_gaussian_std"]), 2) if quality.get("noise_gaussian_std") is not None else None,
            "ood_triggered": None,
            "sv_distance": None,
        },
        "features": {},
    }

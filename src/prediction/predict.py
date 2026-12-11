
import logging
import os
import sys
import cv2
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, "") and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL_PATH = ROOT / "models" / "screening_model.joblib"

from src.feature_extraction.feature_extraction import extract_features
from src.data_processing.e3_features import load_gray, REGIONS, region_features


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

MIN_OCR_CONFIDENCE = 70.0
MIN_BLUR_SCORE = 5.0
SUSPICIOUS_RISK = 50.0
MAX_SUPPORT_DISTANCE = 8.0

_bundle = None
logger = logging.getLogger("edudoc.predict")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

def _validate_bundle(bundle):
    if not isinstance(bundle, dict):
        raise ValueError(
            "Incompatible model artifact: expected a model bundle dict containing "
            "'model' and 'feature_names', got "
            f"{type(bundle).__name__}."
        )

    if "model" not in bundle or "feature_names" not in bundle:
        raise ValueError(
            "Incompatible model bundle: missing required keys 'model' and/or 'feature_names'."
        )

    feature_names = bundle["feature_names"]
    if (
        not isinstance(feature_names, (list, tuple))
        or not feature_names
        or not all(isinstance(name, str) and name for name in feature_names)
    ):
        raise ValueError("Incompatible model bundle: 'feature_names' must be a non-empty list of strings.")

    if len(set(feature_names)) != len(feature_names):
        raise ValueError("Incompatible model bundle: 'feature_names' contains duplicate names.")

    model = bundle["model"]
    if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
        raise ValueError(
            "Incompatible model in bundle: estimator must support predict_proba and expose classes_."
        )

    if 1 not in list(model.classes_):
        raise ValueError("Incompatible model in bundle: model does not contain manipulated class (1).")

    n_features_in = getattr(model, "n_features_in_", None)
    if n_features_in is not None and n_features_in != len(feature_names):
        raise ValueError(
            f"Incompatible model bundle: model expects {n_features_in} features, "
            f"but 'feature_names' has {len(feature_names)}."
        )


def _load_bundle():
    global _bundle

    if _bundle is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {MODEL_PATH}"
            )

        try:
            loaded = joblib.load(MODEL_PATH)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load model artifact from {MODEL_PATH}: {exc}"
            ) from exc

        _validate_bundle(loaded)
        _bundle = loaded

    return _bundle


# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

def extract_prediction_features(image_path):
    """
    Extract baseline quality features and the same
    40 relative features used during model training.
    """
    raw_img = cv2.imread(str(image_path))
    orig_dims = raw_img.shape[:2] if raw_img is not None else None

    # Original five features for image-quality checks
    baseline = extract_features(str(image_path))

    # Same image preprocessing as E3 training
    gray = load_gray(image_path)

    # Extract regional and relative features
    regional = {}

    for region_name, box in REGIONS.items():
        regional.update(
            region_features(gray, box, region_name)
        )

    combined = {
        **baseline,
        **regional
    }

    logger.info("1. Image dimensions: original=%s (H, W), scaled_gray=%s (H, W)", orig_dims, gray.shape)
    logger.info("2. Baseline features: %s", baseline)
    logger.info("3. Total extracted features: %d", len(combined))

    return combined


# --------------------------------------------------
# IMAGE QUALITY CHECK
# --------------------------------------------------

def quality_problems(features):

    problems = []

    if features.get("ocr_confidence", 100.0) < MIN_OCR_CONFIDENCE:
        problems.append(
            "Text could not be read reliably "
            f"(OCR confidence {features['ocr_confidence']:.1f})."
        )

    if features.get("blur_score", 1e9) < MIN_BLUR_SCORE:
        problems.append(
            "Image is too blurry "
            f"(sharpness score {features['blur_score']:.1f})."
        )

    return problems


def _support_vector_distance(model, row):
    """Return Euclidean distance in standardized space to the nearest SVM support vector."""
    if not hasattr(model, "named_steps"):
        return None
    scaler = model.named_steps.get("standardscaler")
    svc = model.named_steps.get("svc")
    if scaler is None or svc is None or not hasattr(svc, "support_vectors_"):
        return None
    scaled = scaler.transform(row)[0]
    sq_dists = np.sum((svc.support_vectors_ - scaled) ** 2, axis=1)
    return float(np.sqrt(np.min(sq_dists)))


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def predict(features):
    """
    Predict whether a document looks genuine or manipulated.
    """

    bundle = _load_bundle()

    names = bundle["feature_names"]
    model = bundle["model"]

    missing = [
        name for name in names
        if name not in features
    ]

    logger.info("0. Loaded model path: %s", MODEL_PATH)
    logger.info("4. Model feature count: %d", len(names))
    logger.info("5. Exact feature names and order: %s", list(names))

    if missing:
        logger.warning("6. Feature integrity: missing=%s", missing)
        raise ValueError(
            f"Missing model features: {missing}"
        )

    # Preserve exactly the training feature order
    row = pd.DataFrame(
        [[features[name] for name in names]],
        columns=names
    )

    values_array = row.to_numpy(dtype=float)
    has_nan = bool(np.isnan(values_array).any())
    has_inf = bool(np.isinf(values_array).any())
    logger.info(
        "6. Feature integrity: missing=%d, has_nan=%s, has_inf=%s",
        len(missing),
        has_nan,
        has_inf,
    )

    if not np.isfinite(values_array).all():
        raise ValueError(
            "Extracted features contain invalid values."
        )

    # Get manipulated-class probability
    classes = list(model.classes_)
    logger.info("7. Model class labels: %s", classes)

    if 1 not in classes:
        raise ValueError(
            "Model does not contain manipulated class (1)."
        )

    probs = model.predict_proba(row)[0]
    genuine_prob = float(probs[classes.index(0)]) if 0 in classes else None
    manipulated_col = classes.index(1)
    manipulated_prob = float(probs[manipulated_col])

    risk = manipulated_prob * 100

    # Image-quality and out-of-distribution checks
    problems = quality_problems(features)
    sv_distance = _support_vector_distance(model, row)
    ood_triggered = sv_distance is not None and sv_distance > MAX_SUPPORT_DISTANCE
    if ood_triggered:
        problems.append(
            "Document layout or image characteristics fall outside the supported "
            f"marksheet template distribution (feature distance {sv_distance:.1f}, "
            f"limit {MAX_SUPPORT_DISTANCE:.1f}); automated score is unreliable."
        )

    if problems:
        status = "Inconclusive"
        reasons = problems

    elif risk >= SUSPICIOUS_RISK:
        status = "Suspicious"
        reasons = [
            f"Model score is {risk:.1f}%, "
            f"above the provisional {SUSPICIOUS_RISK:.0f}% threshold."
        ]

    else:
        status = "Genuine-looking"
        reasons = [
            f"Model score is {risk:.1f}%, "
            f"below the provisional {SUSPICIOUS_RISK:.0f}% threshold."
        ]

    logger.info("8. Probability class 0 (genuine): %s", f"{genuine_prob:.6f}" if genuine_prob is not None else "N/A")
    logger.info("9. Probability class 1 (manipulated): %.6f", manipulated_prob)
    logger.info("10. Final risk score: %.2f%%", risk)
    logger.info(
        "11. Quality & OOD checks: ocr_confidence=%.2f (min %.1f), blur_score=%.2f (min %.1f), sv_distance=%s, MAX_SUPPORT_DISTANCE=%.1f, ood_decision=%s",
        features.get("ocr_confidence", -1.0),
        MIN_OCR_CONFIDENCE,
        features.get("blur_score", -1.0),
        MIN_BLUR_SCORE,
        f"{sv_distance:.2f}" if sv_distance is not None else "N/A",
        MAX_SUPPORT_DISTANCE,
        "OUT_OF_DISTRIBUTION" if ood_triggered else "IN_DISTRIBUTION",
    )
    logger.info("12. Final classification: %s | reasons=%s", status, reasons)

    quality_info = {
        "ocr_confidence": round(float(features["ocr_confidence"]), 1) if "ocr_confidence" in features else None,
        "blur_score": round(float(features["blur_score"]), 1) if "blur_score" in features else None,
        "contrast": round(float(features["contrast"]), 1) if "contrast" in features else None,
        "noise_level": round(float(features["noise_level"]), 2) if "noise_level" in features else None,
        "ocr_passed": bool(features["ocr_confidence"] >= MIN_OCR_CONFIDENCE) if "ocr_confidence" in features else None,
        "blur_passed": bool(features["blur_score"] >= MIN_BLUR_SCORE) if "blur_score" in features else None,
        "ood_triggered": bool(ood_triggered),
        "sv_distance": round(float(sv_distance), 1) if sv_distance is not None else None,
    }

    return {
        "status": status,
        "risk_score": round(risk, 1),
        "score_reliable": not problems,
        "reasons": reasons,
        "quality": quality_info,
        "features": {
            name: features[name]
            for name in names
        }
    }


# --------------------------------------------------
# IMAGE PREDICTION
# --------------------------------------------------

def get_model_version():
    """Active model: 'stage3' (default) or 'e3_v1'. Set EDUDOC_MODEL_VERSION to switch/rollback."""
    version = os.environ.get("EDUDOC_MODEL_VERSION", "stage3").strip().lower()
    if version not in ("stage3", "e3_v1"):
        raise RuntimeError(
            f"Invalid EDUDOC_MODEL_VERSION '{version}'. Use 'stage3' or 'e3_v1'."
        )
    return version


def predict_image(image_path):
    """
    Main backend function: image path in, prediction out.
    Dispatches to Stage 3 (default) or the original E3 v1 model.
    """
    if get_model_version() == "stage3":
        from src.prediction.stage3_adapter import predict_image_stage3
        return predict_image_stage3(image_path)
    result = predict_image_e3_v1(image_path)
    result["model_version"] = "e3_v1"
    return result


def predict_image_e3_v1(image_path):
    """Original E3 v1 pipeline (RBF SVM on 40 fixed-region relative features)."""

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    features = extract_prediction_features(image_path)

    return predict(features)


# --------------------------------------------------
# COMMAND LINE
# --------------------------------------------------

if __name__ == "__main__":

    if len(sys.argv) < 2:
        print(
            "Usage: py src/prediction/predict.py <image_path>"
        )
        sys.exit(1)

    image_path = sys.argv[1]

    try:
        result = predict_image(image_path)

        print("\nDOCUMENT SCREENING RESULT")
        print("-------------------------")

        print("Status:", result["status"])
        print("Risk score:", result["risk_score"], "%")
        print("Score reliable:", result["score_reliable"])

        print("\nReasons:")

        for reason in result["reasons"]:
            print("-", reason)

    except Exception as error:
        print("\nPrediction failed:", error)
        sys.exit(1)



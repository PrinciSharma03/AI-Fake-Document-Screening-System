
import sys
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models" / "e3_corrected_model.joblib"

FEATURE_EXTRACTION_PATH = ROOT / "src" / "feature_extraction"
sys.path.append(str(FEATURE_EXTRACTION_PATH))
sys.path.append(str(ROOT / "src" / "data_processing"))

from feature_extraction import extract_features
from e3_features import load_gray, REGIONS, region_features


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

MIN_OCR_CONFIDENCE = 70.0
MIN_BLUR_SCORE = 5.0
SUSPICIOUS_RISK = 50.0

_bundle = None


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

def _load_bundle():
    global _bundle

    if _bundle is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Corrected model not found: {MODEL_PATH}"
            )

        _bundle = joblib.load(MODEL_PATH)

    return _bundle


# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

def extract_prediction_features(image_path):
    """
    Extract baseline quality features and the same
    40 relative features used during model training.
    """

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

    return {
        **baseline,
        **regional
    }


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

    if missing:
        raise ValueError(
            f"Missing model features: {missing}"
        )

    # Preserve exactly the training feature order
    row = pd.DataFrame(
        [[features[name] for name in names]],
        columns=names
    )

    if not np.isfinite(row.to_numpy(dtype=float)).all():
        raise ValueError(
            "Extracted features contain invalid values."
        )

    # Get manipulated-class probability
    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            "Model does not contain manipulated class (1)."
        )

    manipulated_col = classes.index(1)

    risk = (
        float(model.predict_proba(row)[0][manipulated_col])
        * 100
    )

    # Image-quality checks
    problems = quality_problems(features)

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

    return {
        "status": status,
        "risk_score": round(risk, 1),
        "score_reliable": not problems,
        "reasons": reasons,
        "features": {
            name: features[name]
            for name in names
        }
    }


# --------------------------------------------------
# IMAGE PREDICTION
# --------------------------------------------------

def predict_image(image_path):
    """
    Main backend function: image path in, prediction out.
    """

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

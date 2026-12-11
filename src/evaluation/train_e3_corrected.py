
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "e3" / "features_train.csv"
MODEL_PATH = ROOT / "models" / "screening_model.joblib"

ID_COLUMNS = ["filename", "doc_type", "label", "group_id"]

RELATIVE_SUFFIXES = (
    "_bg_delta",
    "_ink_contrast",
    "_noise_delta",
    "_edge_delta",
)


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training CSV not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    feature_names = [
        col for col in df.columns
        if col not in ID_COLUMNS
        and col.endswith(RELATIVE_SUFFIXES)
    ]

    if len(feature_names) != 40:
        raise ValueError(
            f"Expected 40 relative features, found {len(feature_names)}"
        )

    X = df[feature_names]
    y = df["label"]

    if X.isnull().any().any():
        raise ValueError("Training features contain missing values.")

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Training features contain NaN or infinite values.")

    if not {0, 1}.issubset(set(y.unique())):
        raise ValueError("Training labels must contain both class 0 (genuine) and class 1 (manipulated).")

    print("Training corrected E3 model...")
    print("Training rows:", len(df))
    print("Relative features:", len(feature_names))

    model = make_pipeline(
        StandardScaler(),
        SVC(
            kernel="rbf",
            probability=True,
            random_state=42
        )
    )

    model.fit(X, y)

    if 1 not in list(model.classes_):
        raise ValueError("Trained model does not contain manipulated class (1).")

    bundle = {
        "model": model,
        "feature_names": feature_names,
        "feature_set": "relative",
        "model_name": "SVM",
        "training_rows": len(df),
        "training_groups": int(df["group_id"].nunique()),
        "feature_version": "corrected_e3",
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)

    print("\nCorrected model trained and saved successfully.")
    print("Model:", MODEL_PATH)
    print("Features:", len(feature_names))


if __name__ == "__main__":
    main()

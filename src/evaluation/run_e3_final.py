
import sys
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "processed" / "e3"

TRAIN_CSV = DATA / "features_train.csv"
TEST_CSV = DATA / "features_test.csv"

REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

CV_RESULTS = REPORTS / "e3_model_selection.csv"
FINAL_RESULTS = REPORTS / "e3_final_results.csv"
MODEL_PATH = MODELS / "e3_best_model.joblib"


# --------------------------------------------------
# 2. FEATURE CONFIGURATIONS
# --------------------------------------------------

BASE = [
    "blur_score",
    "noise_level",
    "edge_density",
    "contrast",
    "ocr_confidence",
]


def get_feature_sets(df):

    regional = [
        c for c in df.columns
        if c.endswith(("_bg", "_ink", "_noise", "_edge"))
    ]

    relative = [
        c for c in df.columns
        if c.endswith((
            "_bg_delta",
            "_ink_contrast",
            "_noise_delta",
            "_edge_delta",
        ))
    ]

    feature_sets = {
        "baseline": BASE,
        "regions": regional,
        "relative": relative,
        "baseline+relative": BASE + relative,
        "all": BASE + regional + relative,
    }

    for name, cols in feature_sets.items():

        if not cols:
            raise ValueError(f"No features found for {name}")

        missing = [c for c in cols if c not in df.columns]

        if missing:
            raise ValueError(
                f"Missing features in {name}: {missing}"
            )

    return feature_sets


# --------------------------------------------------
# 3. MODELS AND HYPERPARAMETER SEARCH
# --------------------------------------------------

def get_models():

    models = {

        "logistic_regression": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(
                    max_iter=3000,
                    random_state=42
                )),
            ]),
            {
                "model__C": [0.01, 0.1, 1, 10, 100],
                "model__class_weight": [None, "balanced"],
            }
        ),

        "svm": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("model", SVC()),
            ]),
            {
                "model__C": [0.1, 1, 10, 100],
                "model__gamma": ["scale", "auto", 0.01, 0.1],
                "model__class_weight": [None, "balanced"],
            }
        ),

        "random_forest": (
            RandomForestClassifier(
                random_state=42
            ),
            {
                "n_estimators": [200, 400],
                "max_depth": [None, 5],
                "min_samples_leaf": [1, 2, 4],
                "max_features": ["sqrt", 0.8],
                "class_weight": [None, "balanced"],
            }
        ),
    }

    return models


# --------------------------------------------------
# 4. VALIDATION
# --------------------------------------------------

def validate_data(train, test):

    required = ["filename", "label", "group_id"]

    for column in required:

        if column not in train.columns:
            raise ValueError(
                f"Training CSV missing column: {column}"
            )

        if column not in test.columns:
            raise ValueError(
                f"Test CSV missing column: {column}"
            )

    if not set(train["group_id"]).isdisjoint(
        set(test["group_id"])
    ):
        raise ValueError(
            "Training and test groups overlap!"
        )

    if train["label"].nunique() != 2:
        raise ValueError(
            "Training data must contain both classes."
        )

    if test["label"].nunique() != 2:
        raise ValueError(
            "Test data must contain both classes."
        )

    if train["group_id"].nunique() < 5:
        raise ValueError(
            "At least five training groups are required."
        )


# --------------------------------------------------
# 5. MAIN EXPERIMENT
# --------------------------------------------------

def main():

    # Prevent accidental repeated evaluation of test data
    if FINAL_RESULTS.exists():

        raise FileExistsError(
            "Final test results already exist. "
            "Do not evaluate the test set again."
        )

    REPORTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    print("\nLoading E3 datasets...")

    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)

    validate_data(train, test)

    feature_sets = get_feature_sets(train)

    print("\nTraining rows:", len(train))
    print("Training groups:", train["group_id"].nunique())
    print("Test rows:", len(test))
    print("Test groups:", test["group_id"].nunique())

    print("\nTraining styles:",
          sorted(set(train["edit_style"]) - {"none"}))

    print("Unseen test styles:",
          sorted(set(test["edit_style"]) - {"none"}))

    # --------------------------------------------------
    # A. GROUPED CROSS-VALIDATION MODEL SELECTION
    # --------------------------------------------------

    print("\nStarting hyperparameter tuning...")
    print("This may take a few minutes.\n")

    y_train = train["label"]
    groups = train["group_id"]

    cv = GroupKFold(n_splits=5)

    scoring = {
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
    }

    all_results = []

    best_score = -1
    best_search = None
    best_feature_name = None
    best_model_name = None
    best_features = None
    best_recall = -1

    models = get_models()

    for feature_name, cols in feature_sets.items():

        print("\n================================")
        print("FEATURE SET:", feature_name)
        print("NUMBER OF FEATURES:", len(cols))
        print("================================")

        X_train = train[cols].apply(
            pd.to_numeric,
            errors="raise"
        )

        if X_train.isnull().any().any():
            raise ValueError(
                f"Missing values in {feature_name}"
            )

        for model_name, (model, params) in models.items():

            print(f"\nTuning {model_name}...")

            search = GridSearchCV(
                estimator=model,
                param_grid=params,
                scoring=scoring,
                refit="f1",
                cv=cv,
                n_jobs=-1,
                error_score="raise",
            )

            search.fit(
                X_train,
                y_train,
                groups=groups
            )

            index = search.best_index_

            cv_f1 = search.cv_results_[
                "mean_test_f1"
            ][index]

            cv_recall = search.cv_results_[
                "mean_test_recall"
            ][index]

            cv_precision = search.cv_results_[
                "mean_test_precision"
            ][index]

            print(
                f"Best CV F1: {cv_f1:.3f} | "
                f"Recall: {cv_recall:.3f} | "
                f"Precision: {cv_precision:.3f}"
            )

            all_results.append({
                "feature_set": feature_name,
                "model": model_name,
                "n_features": len(cols),
                "cv_f1": round(cv_f1, 3),
                "cv_recall": round(cv_recall, 3),
                "cv_precision": round(cv_precision, 3),
                "best_params": str(search.best_params_),
            })

            # Select using F1, then recall as tie-breaker
            if (
                cv_f1 > best_score
                or (
                    cv_f1 == best_score
                    and cv_recall > best_recall
                )
            ):

                best_score = cv_f1
                best_recall = cv_recall

                best_search = search
                best_feature_name = feature_name
                best_model_name = model_name
                best_features = cols

    # --------------------------------------------------
    # B. SAVE MODEL SELECTION RESULTS
    # --------------------------------------------------

    results_df = pd.DataFrame(all_results)

    results_df = results_df.sort_values(
        by=["cv_f1", "cv_recall"],
        ascending=False
    )

    results_df.to_csv(
        CV_RESULTS,
        index=False
    )

    print("\n\nMODEL SELECTION RESULTS")
    print(results_df.to_string(index=False))

    print("\nSelected candidate:")
    print("Feature set:", best_feature_name)
    print("Model:", best_model_name)
    print("CV F1:", round(best_score, 3))
    print("CV Recall:", round(best_recall, 3))
    print("Parameters:", best_search.best_params_)

    # --------------------------------------------------
    # C. FINAL EVALUATION ON UNSEEN TEST DATA
    # --------------------------------------------------

    print("\n================================")
    print("FINAL UNSEEN-STYLE EVALUATION")
    print("================================")

    X_test = test[best_features].apply(
        pd.to_numeric,
        errors="raise"
    )

    if X_test.isnull().any().any():
        raise ValueError(
            "Missing values in test features."
        )

    # GridSearchCV refit=True has already trained
    # the selected model on all training data.
    final_model = best_search.best_estimator_

    predictions = final_model.predict(X_test)

    y_test = test["label"]

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    print("\nFINAL TEST METRICS")

    print(f"Accuracy : {accuracy:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall   : {recall:.3f}")
    print(f"F1-score : {f1:.3f}")

    print("\nConfusion Matrix:")
    print(f"TN: {tn} | FP: {fp}")
    print(f"FN: {fn} | TP: {tp}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Genuine", "Manipulated"],
            zero_division=0
        )
    )

    # --------------------------------------------------
    # D. SAVE FINAL MODEL AND RESULTS
    # --------------------------------------------------

    joblib.dump(
        final_model,
        MODEL_PATH
    )

    final_result = pd.DataFrame([{
        "feature_set": best_feature_name,
        "model": best_model_name,
        "n_features": len(best_features),
        "cv_f1": round(best_score, 3),
        "test_accuracy": round(accuracy, 3),
        "test_precision": round(precision, 3),
        "test_recall": round(recall, 3),
        "test_f1": round(f1, 3),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "best_params": str(best_search.best_params_),
    }])

    final_result.to_csv(
        FINAL_RESULTS,
        index=False
    )

    print("\nSaved files:")
    print("CV comparison:", CV_RESULTS)
    print("Final results:", FINAL_RESULTS)
    print("Trained model:", MODEL_PATH)

    print("\nFinal evaluation completed.")


if __name__ == "__main__":
    main()

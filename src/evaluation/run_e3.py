
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_predict


# Project root
ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, "") and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import the same models and evaluation metrics used in earlier experiments
from src.evaluation.run_experiments import make_models, score_row


# E3 dataset paths
DATA = ROOT / "data" / "processed" / "e3"

TRAIN_CSV = DATA / "features_train.csv"

# Keep E3 results separate from E0-E2
E3_RESULTS_CSV = ROOT / "reports" / "e3_results_table.csv"


# Five baseline features
BASE = [
    "blur_score",
    "noise_level",
    "edge_density",
    "contrast",
    "ocr_confidence",
]


def pick(df, which):
    """
    Select the required feature group.
    """

    # Regional features
    reg = [
        c for c in df.columns
        if c.endswith(("_bg", "_ink", "_noise", "_edge"))
    ]

    # Relative regional features
    rel = [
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
        "regions": reg,
        "relative": rel,
        "baseline+relative": BASE + rel,
    }

    cols = feature_sets[which]

    if not cols:
        raise ValueError(f"No features found for '{which}'")

    missing = [c for c in cols if c not in df.columns]

    if missing:
        raise ValueError(f"Missing features in CSV: {missing}")

    return cols


def main():

    parser = argparse.ArgumentParser(
        description="Run E3 grouped cross-validation experiments"
    )

    parser.add_argument(
        "--name",
        required=True,
        help="Experiment name, e.g. E3_baseline"
    )

    parser.add_argument(
        "--set",
        required=True,
        choices=[
            "baseline",
            "regions",
            "relative",
            "baseline+relative",
        ],
        help="Feature configuration to evaluate"
    )

    args = parser.parse_args()

    # Load TRAINING data only.
    # The unseen-style test set remains untouched for final evaluation.
    train = pd.read_csv(TRAIN_CSV)

    # Validate required columns
    required = ["label", "group_id", "edit_style"]

    for column in required:
        if column not in train.columns:
            raise ValueError(f"Required column missing: {column}")

    # Select features
    cols = pick(train, args.set)

    X = train[cols].apply(pd.to_numeric, errors="raise")
    y = train["label"]
    groups = train["group_id"]

    if X.isnull().any().any():
        raise ValueError("Missing values found in training features.")

    if y.nunique() != 2:
        raise ValueError("Training data must contain both classes.")

    if groups.nunique() < 5:
        raise ValueError("At least 5 unique groups are required.")

    print(f"\nExperiment: {args.name}")
    print(f"Feature set: {args.set}")
    print(f"Number of features: {len(cols)}")
    print(f"Training rows: {len(train)}")
    print(f"Training groups: {groups.nunique()}")
    print(
        "Training manipulation styles:",
        sorted(set(train["edit_style"]) - {"none"})
    )

    print("\nStarting grouped 5-fold cross-validation...\n")

    rows = []

    # Evaluate all three models using the same grouped folds
    for model_name, model in make_models().items():

        predictions = cross_val_predict(
            model,
            X,
            y,
            groups=groups,
            cv=GroupKFold(n_splits=5)
        )

        rows.append(
            score_row(
                args.name,
                model_name,
                "5-fold CV (train styles)",
                y,
                predictions,
                len(cols)
            )
        )

    # Display results
    table = pd.DataFrame(rows)

    print(
        table.drop(
            columns=["experiment", "n_features"]
        ).to_string(index=False)
    )

    # Create reports folder if needed
    E3_RESULTS_CSV.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Replace previous rows if this experiment name already exists
    if E3_RESULTS_CSV.exists():

        old = pd.read_csv(E3_RESULTS_CSV)

        table = pd.concat(
            [
                old[old["experiment"] != args.name],
                table
            ],
            ignore_index=True
        )

    # Save E3 results
    table.to_csv(
        E3_RESULTS_CSV,
        index=False
    )

    print(f"\nE3 results saved to: {E3_RESULTS_CSV}")
    print("The unseen-style test set has NOT been evaluated.")


if __name__ == "__main__":
    main()

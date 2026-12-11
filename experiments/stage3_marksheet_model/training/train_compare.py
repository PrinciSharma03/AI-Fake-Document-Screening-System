"""Train and compare Stage 3 models on identical group-separated splits.

Strict leakage rules:
- Hyperparameters, feature set choice, and optional decision threshold are selected ONLY
  using `split == 'validation'` (never `split == 'test'`).
- Every trained model is saved separately inside `experiments/stage3_marksheet_model/models/`.
"""

# Lets type hints like `np.ndarray | None` be written in a modern style on any Python version.
from __future__ import annotations

# Standard-library imports: hashlib makes a SHA-256 fingerprint of saved files, json writes
# reports, sys edits the import path, Path handles file paths, Any is a type hint.
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

# Third-party imports: joblib saves/loads trained models, numpy does number arrays, pandas reads
# the features CSV.
import joblib
import numpy as np
import pandas as pd
# The tree-based and ensemble models from scikit-learn that will be compared: Extra Trees,
# Gradient Boosting, Histogram Gradient Boosting, Random Forest, and a Voting ensemble.
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
# Logistic Regression - the model that finally won and is used in the app.
from sklearn.linear_model import LogisticRegression
# Metric functions used to judge models: accuracy, confusion matrix, F1, precision, recall and
# ROC-AUC.
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
# More model/tools: MLP (a small neural network), Pipeline (chains steps like scaling then model),
# StandardScaler (puts all features on the same scale), SVC (Support Vector Machine).
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Finds the project's root folder (3 levels above this file) so paths work no matter where the
# script is run from.
REPO_ROOT = Path(__file__).resolve().parents[3]
# If the project root is not already on Python's import path, add it, so the `experiments...`
# imports below work.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Imports project settings from config.py: path of the features CSV, folders for saved models and
# reports, and RANDOM_SEED (=42) so results are repeatable.
from experiments.stage3_marksheet_model.config import (
    FEATURES_CSV_PATH,
    MODELS_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
)
# Imports the list of all 104 forensic feature names and how they are grouped (e.g. noise, JPEG,
# texture, global) from forensic_features.py.
from experiments.stage3_marksheet_model.features.forensic_features import (
    ALL_STAGE3_FEATURES,
    FEATURE_GROUPS,
)


# FUNCTION compute_metrics: takes true labels, predicted labels and (optionally) predicted
# probabilities, and returns a dictionary of performance numbers. Used for training and validation
# scoring.
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None) -> dict[str, Any]:
    # Builds the confusion matrix: tn = genuine correctly kept genuine, fp = genuine wrongly
    # flagged, fn = manipulated missed, tp = manipulated caught. `labels=[0, 1]` fixes the order;
    # `.ravel()` unpacks the 2x2 grid into 4 numbers.
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)
    # False Positive Rate = fp / (fp + tn): share of genuine documents wrongly flagged. The `if`
    # avoids dividing by zero.
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else None
    # False Negative Rate = fn / (fn + tp): share of manipulated documents that were missed.
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else None
    # ROC-AUC: how well the probabilities separate the two classes. Only computed if probabilities
    # were given and both classes exist in the data.
    auc = float(roc_auc_score(y_true, y_prob)) if y_prob is not None and len(np.unique(y_true)) == 2 else None
    # Start of the returned dictionary of results.
    return {
        # Number of samples evaluated.
        "n": int(len(y_true)),
        # Accuracy = correct predictions / all predictions; precision = of those flagged
        # manipulated, how many truly were; recall = of all truly manipulated, how many were
        # found; F1 = balance of precision and recall. Rounded to 4 decimals. `zero_division=0`
        # prevents errors on empty cases.
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        # FPR, FNR and ROC-AUC rounded, or None if they could not be computed.
        "fpr": round(fpr, 4) if fpr is not None else None,
        "fnr": round(fnr, 4) if fnr is not None else None,
        "roc_auc": round(auc, 4) if auc is not None else None,
        # The four raw confusion-matrix counts, kept in the output for reports.
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


# FUNCTION _candidate_specs: returns the list of all models to try. Each entry has three parts: a
# name, a builder function that creates the model from a settings dictionary `p`, and a grid
# (list) of settings to test.
def _candidate_specs() -> list[tuple[str, Any, list[dict[str, Any]]]]:
    # Start of the list of candidate models.
    return [
        # Candidate 1: LOGISTIC REGRESSION (the eventual winner).
        (
            "logistic_regression",
            # Builder: a Pipeline of (1) StandardScaler so features share one scale, then (2)
            # LogisticRegression. `max_iter=3000` gives it enough steps to converge;
            # `random_state` fixes randomness; `**p` inserts the settings being tested.
            lambda p: Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=3000, random_state=RANDOM_SEED, **p)),
                ]
            ),
            # Grid: C (regularisation strength; smaller = simpler model) in 4 values x
            # class_weight (none or 'balanced') = 8 combinations.
            [{"C": c, "class_weight": cw} for c in (0.1, 0.5, 2.0, 10.0) for cw in (None, "balanced")],
        ),
        # Candidate 2: SVM with RBF kernel (non-linear). Scaled first; `probability=True` lets it
        # output probabilities. Grid: 3 values of C x 3 values of gamma = 9 combinations.
        (
            "svm_rbf",
            lambda p: Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", SVC(kernel="rbf", probability=True, random_state=RANDOM_SEED, **p)),
                ]
            ),
            [{"C": c, "gamma": g, "class_weight": None} for c in (1.0, 4.0, 16.0) for g in ("scale", 0.02, 0.05)],
        ),
        # Candidate 3: RANDOM FOREST - 350 decision trees voting together. Grid varies tree depth
        # and minimum samples per leaf (9 combos). `n_jobs=-1` uses all CPU cores.
        (
            "random_forest",
            lambda p: RandomForestClassifier(n_estimators=350, n_jobs=-1, random_state=RANDOM_SEED, **p),
            [
                {"max_depth": md, "min_samples_leaf": msl}
                for md in (12, 20, None)
                for msl in (1, 3, 6)
            ],
        ),
        # Candidate 4: EXTRA TREES - like Random Forest but with more randomness in splits. Grid:
        # depth x minimum leaf size (6 combos).
        (
            "extra_trees",
            lambda p: ExtraTreesClassifier(n_estimators=350, n_jobs=-1, random_state=RANDOM_SEED, **p),
            [
                {"max_depth": md, "min_samples_leaf": msl}
                for md in (14, 24, None)
                for msl in (1, 3)
            ],
        ),
        # Candidate 5: HISTOGRAM GRADIENT BOOSTING - builds trees one after another, each fixing
        # the previous one's mistakes. Grid: iterations, learning rate, leaves, regularisation (16
        # combos).
        (
            "hist_gradient_boosting",
            lambda p: HistGradientBoostingClassifier(random_state=RANDOM_SEED, **p),
            [
                {"max_iter": mi, "learning_rate": lr, "max_leaf_nodes": mln, "l2_regularization": l2}
                for mi in (180, 320)
                for lr in (0.04, 0.08)
                for mln in (25, 45)
                for l2 in (0.5, 2.0)
            ],
        ),
        # Candidate 6: GRADIENT BOOSTING (classic version). Grid: number of trees, learning rate,
        # depth (8 combos); `subsample` 0.85 uses 85% of data per tree.
        (
            "gradient_boosting",
            lambda p: GradientBoostingClassifier(random_state=RANDOM_SEED, **p),
            [
                {"n_estimators": ne, "learning_rate": lr, "max_depth": md, "subsample": 0.85}
                for ne in (160, 260)
                for lr in (0.05, 0.08)
                for md in (3, 4)
            ],
        ),
        # Candidate 7: MLP NEURAL NETWORK with two hidden layers (128 and 64 neurons).
        # `early_stopping` stops training when validation stops improving. Grid: 3 values of alpha
        # (regularisation).
        (
            "mlp_classifier",
            lambda p: Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        MLPClassifier(
                            hidden_layer_sizes=(128, 64),
                            early_stopping=True,
                            validation_fraction=0.12,
                            max_iter=500,
                            random_state=RANDOM_SEED,
                            **p,
                        ),
                    ),
                ]
            ),
            [{"alpha": a} for a in (1e-3, 1e-2, 5e-2)],
        ),
        # Candidate 8: SOFT-VOTING ENSEMBLE - combines three models and averages their predicted
        # probabilities.
        (
            "soft_voting_ensemble",
            lambda p: VotingClassifier(
                # The three members: Logistic Regression (scaled), Histogram Gradient Boosting,
                # and Extra Trees.
                estimators=[
                    (
                        "lr",
                        Pipeline(
                            [
                                ("scaler", StandardScaler()),
                                ("clf", LogisticRegression(C=0.5, max_iter=3000, random_state=RANDOM_SEED)),
                            ]
                        ),
                    ),
                    (
                        "hgb",
                        HistGradientBoostingClassifier(
                            max_iter=240,
                            learning_rate=0.05,
                            max_leaf_nodes=31,
                            l2_regularization=1.5,
                            random_state=RANDOM_SEED,
                        ),
                    ),
                    (
                        "et",
                        ExtraTreesClassifier(
                            n_estimators=350,
                            max_depth=18,
                            min_samples_leaf=2,
                            n_jobs=-1,
                            random_state=RANDOM_SEED,
                        ),
                    ),
                # `voting='soft'` averages probabilities; `weights` says how much each member
                # counts (taken from the grid below).
                ],
                voting="soft",
                weights=p["weights"],
            ),
            # Grid: three different weightings of the three members. Closes the list of
            # candidates.
            [{"weights": [1.2, 1.0, 1.0]}, {"weights": [1.5, 1.0, 0.8]}, {"weights": [1.0, 1.2, 1.0]}],
        ),
    ]


# FUNCTION verify_split_integrity: safety check that the train/validation/test split has no data
# leakage. Stops with an error if it finds any.
def verify_split_integrity(df: pd.DataFrame) -> None:
    # For each document group (a genuine page and its tampered twin), count how many different
    # splits it appears in.
    grp_splits = df.groupby("document_group_id")["split"].nunique()
    # Any group that appears in more than one split is a leak (e.g. genuine page in training, its
    # tampered twin in testing).
    leaked = grp_splits[grp_splits > 1].index.tolist()
    # If leaks exist, stop and report the first 10 group IDs.
    if leaked:
        raise ValueError(f"Group split leakage detected across splits: {leaked[:10]}")
    # Collect all template IDs used in the training and validation splits.
    tv_tmpls = set(df[df["split"].isin(["train", "validation"])]["template_id"])
    # Collect template IDs of the 'unseen test templates' - layouts reserved for testing
    # generalisation.
    unseen_test = set(df[df["eval_cohort"] == "unseen_test_template"]["template_id"])
    # If any test-only template also appears in training/validation, stop with an error. This
    # guarantees the unseen-template test really is unseen.
    if tv_tmpls & unseen_test:
        raise ValueError(f"Unseen test templates leaked into train/val: {tv_tmpls & unseen_test}")


# MAIN FUNCTION train_and_compare_models: runs the whole training and model-selection process and
# returns a summary.
def train_and_compare_models(features_csv: Path = FEATURES_CSV_PATH) -> dict[str, Any]:
    # Reads the features CSV (2,600 rows: one per image) into a table.
    df = pd.read_csv(features_csv)
    # Runs the leakage check from above before doing anything else.
    verify_split_integrity(df)

    # TRAIN set: rows whose split is 'train' (1,820 images). `reset_index` renumbers rows from 0.
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    # VALIDATION set: rows whose split is 'validation' (390 images), used to choose models and
    # settings.
    val_df = df[df["split"] == "validation"].reset_index(drop=True)
    # A True/False list marking which validation rows come from unseen templates, used to measure
    # generalisation to new layouts.
    val_unseen_mask = (val_df["eval_cohort"] == "unseen_val_template").to_numpy()

    # Labels (answers): 0 = genuine, 1 = manipulated, for train and validation.
    y_train = train_df["authenticity_label"].to_numpy(dtype=int)
    y_val = val_df["authenticity_label"].to_numpy(dtype=int)

    # Builds the 97-feature list: take every feature group EXCEPT 'global', and gather their
    # feature names.
    forensic_no_global = [
        f
        for grp, cols in FEATURE_GROUPS.items()
        if grp != "global"
        for f in cols
    ]
    # The two feature sets to compare: 'forensic_no_global_97' (97 features) and 'all_104' (all
    # features).
    feature_sets: dict[str, list[str]] = {
        f"forensic_no_global_{len(forensic_no_global)}": forensic_no_global,
        f"all_{len(ALL_STAGE3_FEATURES)}": list(ALL_STAGE3_FEATURES),
    }

    # Creates the models and reports folders if they do not exist.
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # `comparison_rows` will collect one result row per model/feature-set; `best_overall` will
    # hold the overall winner (starts empty).
    comparison_rows: list[dict[str, Any]] = []
    best_overall: dict[str, Any] | None = None

    # OUTER LOOP: go through each feature set (97 features, then 104 features).
    for fset_name, fcols in feature_sets.items():
        # Select only that feature set's columns from the train and validation tables and convert
        # to number arrays (X = inputs).
        X_train = train_df[fcols].to_numpy(dtype=np.float64)
        X_val = val_df[fcols].to_numpy(dtype=np.float64)

        # MIDDLE LOOP: go through each of the 8 candidate models.
        for model_name, builder, grid in _candidate_specs():
            # Trackers for the best settings found so far for this model (starts at -1 so any
            # score beats it).
            best_cfg_score = -1.0
            best_payload: dict[str, Any] | None = None

            # INNER LOOP: try every settings combination in this model's grid.
            for params in grid:
                # Create a model with these settings and TRAIN it (`fit`) on the training data
                # only.
                est = builder(params)
                est.fit(X_train, y_train)
                # Predict on validation: `val_prob` is the probability each image is manipulated;
                # `val_pred` turns it into 0/1 using the default 0.5 cut-off; `tr_pred` does the
                # same on training data (to check for overfitting).
                val_prob = est.predict_proba(X_val)[:, 1]
                val_pred = (val_prob >= 0.5).astype(int)
                tr_pred = (est.predict_proba(X_train)[:, 1] >= 0.5).astype(int)

                # Score validation results overall and on the unseen-template part only. The
                # selection score is the average of the two F1 scores, so settings that generalise
                # to new layouts are preferred.
                val_m = compute_metrics(y_val, val_pred, val_prob)
                val_unseen_m = compute_metrics(y_val[val_unseen_mask], val_pred[val_unseen_mask], val_prob[val_unseen_mask])
                # Selection score balances overall validation F1 and unseen-template validation F1
                sel_score = 0.5 * val_m["f1"] + 0.5 * val_unseen_m["f1"]

                # If these settings beat the best so far for this model, remember them (and
                # compute training metrics).
                if sel_score > best_cfg_score:
                    best_cfg_score = sel_score
                    tr_m = compute_metrics(y_train, tr_pred)
                    # Stores the best model, its settings, its validation probabilities and its
                    # metrics in `best_payload`.
                    best_payload = {
                        "estimator": est,
                        "params": params,
                        "val_prob": val_prob,
                        "val_metrics": val_m,
                        "val_unseen_metrics": val_unseen_m,
                        "train_metrics": tr_m,
                    }

            # Sanity check: at least one setting must have been recorded.
            assert best_payload is not None
            # THRESHOLD TUNING. Start from the default 0.50 and the F1 it gives on validation.
            # Tune probability threshold strictly on validation set (optimize F1 with recall >= precision preference)
            val_prob = best_payload["val_prob"]
            best_thr = 0.50
            best_thr_f1 = best_payload["val_metrics"]["f1"]
            # Try thresholds from 0.35 to 0.65 (31 steps). Lower threshold = flag more documents
            # (higher recall); higher = stricter. Keep a new threshold only if it improves
            # validation F1.
            for thr in np.linspace(0.35, 0.65, 31):
                vp = (val_prob >= thr).astype(int)
                sc = f1_score(y_val, vp, zero_division=0)
                if sc > best_thr_f1 + 1e-6:
                    best_thr_f1 = float(sc)
                    best_thr = float(round(float(thr), 3))

            # Recompute validation metrics (overall and unseen-template) using the chosen
            # threshold.
            val_tuned_m = compute_metrics(y_val, (val_prob >= best_thr).astype(int), val_prob)
            val_unseen_tuned_m = compute_metrics(
                y_val[val_unseen_mask],
                (val_prob[val_unseen_mask] >= best_thr).astype(int),
                val_prob[val_unseen_mask],
            )

            # Name and path for saving this model's file, e.g.
            # stage3_forensic_no_global_97_logistic_regression.joblib.
            artifact_name = f"stage3_{fset_name}_{model_name}.joblib"
            artifact_path = MODELS_DIR / artifact_name
            # The 'bundle' saved to disk: the model plus everything needed to use it later -
            # feature names (and order), threshold, settings, seed and row counts. The app reads
            # this bundle.
            bundle = {
                "model": best_payload["estimator"],
                "model_name": model_name,
                "feature_set": fset_name,
                "feature_names": fcols,
                "threshold": best_thr,
                "best_params": best_payload["params"],
                "train_rows": int(len(train_df)),
                "val_rows": int(len(val_df)),
                "seed": RANDOM_SEED,
                "stage": "stage3_experimental_marksheet_only",
            }
            # Saves the bundle to a .joblib file, then computes its SHA-256 fingerprint so the
            # exact file can be verified later.
            joblib.dump(bundle, artifact_path)
            sha = hashlib.sha256(artifact_path.read_bytes()).hexdigest()

            # One row of the comparison table for this model/feature-set: its settings, threshold,
            # training metrics, validation metrics, file path and fingerprint.
            row = {
                "feature_set": fset_name,
                "n_features": len(fcols),
                "model": model_name,
                "best_params": json.dumps(best_payload["params"]),
                "tuned_threshold": best_thr,
                "train_acc": best_payload["train_metrics"]["accuracy"],
                "train_f1": best_payload["train_metrics"]["f1"],
                "val_acc_05": best_payload["val_metrics"]["accuracy"],
                "val_f1_05": best_payload["val_metrics"]["f1"],
                "val_unseen_acc_05": best_payload["val_unseen_metrics"]["accuracy"],
                "val_unseen_f1_05": best_payload["val_unseen_metrics"]["f1"],
                "val_acc_tuned": val_tuned_m["accuracy"],
                "val_prec_tuned": val_tuned_m["precision"],
                "val_rec_tuned": val_tuned_m["recall"],
                "val_f1_tuned": val_tuned_m["f1"],
                "val_auc": val_tuned_m["roc_auc"],
                "val_unseen_acc_tuned": val_unseen_tuned_m["accuracy"],
                "val_unseen_f1_tuned": val_unseen_tuned_m["f1"],
                "artifact_path": str(artifact_path.relative_to(REPO_ROOT)).replace("\\", "/"),
                "artifact_sha256": sha,
            }
            # Adds this row to the list that becomes the comparison CSV.
            comparison_rows.append(row)

            # RANKING SCORE to choose the overall winner: 50% validation F1 + 40% unseen-template
            # F1 + 10% ROC-AUC. Only validation data is used.
            # Composite validation rank: unseen template performance + overall validation F1 & AUC
            rank_score = 0.50 * val_tuned_m["f1"] + 0.40 * val_unseen_tuned_m["f1"] + 0.10 * (val_tuned_m["roc_auc"] or 0.0)
            # If this model's score beats the best so far (or none exists yet), it becomes the
            # current overall best.
            if best_overall is None or rank_score > best_overall["rank_score"]:
                best_overall = {
                    "rank_score": rank_score,
                    "row": row,
                    "bundle": bundle,
                    "artifact_path": artifact_path,
                }

    # After all 16 combinations (2 feature sets x 8 models): turn the rows into a table sorted by
    # unseen-template F1, then F1, then AUC (best first).
    comp_df = pd.DataFrame(comparison_rows).sort_values(
        by=["val_unseen_f1_tuned", "val_f1_tuned", "val_auc"],
        ascending=False,
    )
    # Saves that comparison table as phase3_validation_model_comparison.csv - the evidence of
    # which models were compared.
    comp_csv = REPORTS_DIR / "phase3_validation_model_comparison.csv"
    comp_df.to_csv(comp_csv, index=False)

    # Sanity check that a winner exists.
    assert best_overall is not None
    # Saves the winner as stage3_selected_best_model.joblib - THE FILE THE WEB APP LOADS - and
    # records its fingerprint.
    selected_path = MODELS_DIR / "stage3_selected_best_model.joblib"
    joblib.dump(best_overall["bundle"], selected_path)
    selected_sha = hashlib.sha256(selected_path.read_bytes()).hexdigest()

    # Builds a summary: which model, feature set and threshold won, the file path, fingerprint and
    # its validation metrics.
    summary = {
        "selected_model": best_overall["row"]["model"],
        "selected_feature_set": best_overall["row"]["feature_set"],
        "selected_threshold": best_overall["row"]["tuned_threshold"],
        "selected_artifact": str(selected_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "selected_sha256": selected_sha,
        "validation_metrics_row": best_overall["row"],
        "comparison_csv": str(comp_csv.relative_to(REPO_ROOT)).replace("\\", "/"),
    }
    # Writes the summary to phase3_model_selection_summary.json.
    (REPORTS_DIR / "phase3_model_selection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Prints the sorted validation comparison table and the name of the selected model to the
    # screen.
    print("Model selection complete on validation set:")
    print(comp_df[["feature_set", "model", "val_acc_tuned", "val_prec_tuned", "val_rec_tuned", "val_f1_tuned", "val_unseen_acc_tuned", "val_unseen_f1_tuned"]].to_string(index=False))
    print(f"\nSelected best model: {summary['selected_model']} ({summary['selected_feature_set']}) sha256={selected_sha}")
    # Returns the summary so other code can use it.
    return summary


# Runs training only when this file is executed directly (e.g. `python -m
# experiments.stage3_marksheet_model.training.train_compare`), not when imported.
if __name__ == "__main__":
    train_and_compare_models()

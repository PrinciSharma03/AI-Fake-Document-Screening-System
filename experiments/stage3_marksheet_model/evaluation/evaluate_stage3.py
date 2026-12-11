"""Independent test evaluation and E3 v1 vs Stage 3 side-by-side comparison."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.stage3_marksheet_model.config import (
    FEATURES_CSV_PATH,
    MODELS_DIR,
    REPORTS_DIR,
)
from src.prediction.predict import predict_image
from src.v2.evaluation.protocols import compute_binary_screening_metrics


def _eval_binary(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)
    n = int(len(y_true))
    n_neg = tn + fp
    n_pos = tp + fn
    acc = round(float(accuracy_score(y_true, y_pred)), 4) if n > 0 else None
    prec = round(float(precision_score(y_true, y_pred, zero_division=0)), 4) if (tp + fp) > 0 and n_neg > 0 else None
    rec = round(float(recall_score(y_true, y_pred, zero_division=0)), 4) if n_pos > 0 else None
    f1 = round(float(f1_score(y_true, y_pred, zero_division=0)), 4) if (n_pos > 0 and n_neg > 0) else None
    fpr = round(float(fp / n_neg), 4) if n_neg > 0 else None
    fnr = round(float(fn / n_pos), 4) if n_pos > 0 else None
    auc = round(float(roc_auc_score(y_true, y_prob)), 4) if (y_prob is not None and len(np.unique(y_true)) == 2) else None
    return {
        "n": n,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "fpr": fpr,
        "fnr": fnr,
        "roc_auc": auc,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def _run_e3v1_worker(img_relpath: str) -> dict[str, Any]:
    img_abs = REPO_ROOT / img_relpath
    try:
        res = predict_image(img_abs)
        status = str(res["status"])
        pred_label = 1 if status == "Suspicious" else (0 if status == "Genuine-looking" else None)
        return {
            "status": status,
            "pred_label": pred_label,
            "risk_score": float(res.get("risk_score", 0.0)),
            "error": "",
        }
    except Exception as exc:
        return {"status": "Inconclusive", "pred_label": None, "risk_score": 0.0, "error": str(exc)}


def evaluate_stage3_on_test(features_csv: Path = FEATURES_CSV_PATH) -> dict[str, Any]:
    df = pd.read_csv(features_csv)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    y_test = test_df["authenticity_label"].to_numpy(dtype=int)

    selected_path = MODELS_DIR / "stage3_selected_best_model.joblib"
    selected_bundle = joblib.load(selected_path)
    sel_cols = selected_bundle["feature_names"]
    sel_thr = float(selected_bundle["threshold"])
    sel_model = selected_bundle["model"]

    X_test_sel = test_df[sel_cols].to_numpy(dtype=np.float64)
    sel_prob = sel_model.predict_proba(X_test_sel)[:, 1]
    sel_pred = (sel_prob >= sel_thr).astype(int)

    overall_m = _eval_binary(y_test, sel_pred, sel_prob)
    per_class_report = classification_report(
        y_test, sel_pred, target_names=["Genuine (0)", "Manipulated (1)"], output_dict=True, zero_division=0
    )

    # Cohort breakdown
    cohort_rows: list[dict[str, Any]] = []
    for cohort, cdf in test_df.groupby("eval_cohort", sort=True):
        idx = cdf.index.to_numpy()
        cm = _eval_binary(y_test[idx], sel_pred[idx], sel_prob[idx])
        cohort_rows.append({"eval_cohort": str(cohort), **cm})

    # Document type breakdown
    doctype_rows: list[dict[str, Any]] = []
    for dtype, ddf in test_df.groupby("document_type", sort=True):
        idx = ddf.index.to_numpy()
        dm = _eval_binary(y_test[idx], sel_pred[idx], sel_prob[idx])
        doctype_rows.append({"document_type": str(dtype), **dm})

    # Manipulation type recall breakdown
    manip_rows: list[dict[str, Any]] = []
    for mtype, mdf in test_df.groupby("manipulation_type", sort=True):
        idx = mdf.index.to_numpy()
        sub_y = y_test[idx]
        sub_p = sel_pred[idx]
        correct = int(np.sum(sub_y == sub_p))
        manip_rows.append(
            {
                "manipulation_type": str(mtype),
                "n": int(len(idx)),
                "true_label": int(sub_y[0]),
                "accuracy_or_detection_rate": round(float(correct / len(idx)), 4),
                "flagged_manipulated": int(np.sum(sub_p == 1)),
                "flagged_genuine": int(np.sum(sub_p == 0)),
            }
        )

    # Evaluate all compared model bundles on identical test split
    model_test_rows: list[dict[str, Any]] = []
    candidate_paths = [
        p
        for p in sorted(MODELS_DIR.glob("stage3_*.joblib"))
        if p.name != "stage3_selected_best_model.joblib"
    ]
    for mpath in candidate_paths:
        bnd = joblib.load(mpath)
        X_m = test_df[bnd["feature_names"]].to_numpy(dtype=np.float64)
        pr = bnd["model"].predict_proba(X_m)[:, 1]
        pd_lbl = (pr >= float(bnd["threshold"])).astype(int)
        mm = _eval_binary(y_test, pd_lbl, pr)
        unseen_mask = (test_df["eval_cohort"] == "unseen_test_template").to_numpy()
        um = _eval_binary(y_test[unseen_mask], pd_lbl[unseen_mask], pr[unseen_mask])
        model_test_rows.append(
            {
                "model": bnd["model_name"],
                "feature_set": bnd["feature_set"],
                "threshold": bnd["threshold"],
                "test_acc": mm["accuracy"],
                "test_prec": mm["precision"],
                "test_rec": mm["recall"],
                "test_f1": mm["f1"],
                "test_auc": mm["roc_auc"],
                "unseen_tmpl_acc": um["accuracy"],
                "unseen_tmpl_f1": um["f1"],
                "tn": mm["tn"],
                "fp": mm["fp"],
                "fn": mm["fn"],
                "tp": mm["tp"],
            }
        )

    # Side-by-side E3 v1 evaluation on identical test split (production bundle untouched)
    workers = min(8, max(2, (os.cpu_count() or 4) - 2))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        e3_outs = list(pool.map(_run_e3v1_worker, test_df["image_path"].tolist()))

    e3_statuses = [o["status"] for o in e3_outs]
    e3_preds = [o["pred_label"] for o in e3_outs]
    e3_overall_cov = compute_binary_screening_metrics(y_test.tolist(), e3_preds, statuses=e3_statuses)

    e3_vs_s3: list[dict[str, Any]] = []
    for label_slice, mask in (
        ("overall_test_all_390", np.ones(len(test_df), dtype=bool)),
        ("e3v1_unseen_resample_80", (test_df["eval_cohort"] == "e3v1_unseen_resample").to_numpy()),
        ("unseen_test_template_240", (test_df["eval_cohort"] == "unseen_test_template").to_numpy()),
        ("familiar_test_70", (test_df["eval_cohort"] == "familiar_test").to_numpy()),
    ):
        idx = np.where(mask)[0]
        e3_m = compute_binary_screening_metrics(
            [int(y_test[i]) for i in idx],
            [e3_preds[i] for i in idx],
            statuses=[e3_statuses[i] for i in idx],
        )
        s3_m = compute_binary_screening_metrics(
            [int(y_test[i]) for i in idx],
            [int(sel_pred[i]) for i in idx],
            statuses=["Suspicious" if sel_pred[i] == 1 else "Genuine-looking" for i in idx],
        )
        e3_vs_s3.append(
            {
                "slice": label_slice,
                "e3v1_coverage_pct": e3_m["coverage_pct"],
                "e3v1_inconclusive": e3_m["n_inconclusive"],
                "e3v1_decisive_precision": e3_m["precision"],
                "e3v1_decisive_recall": e3_m["recall"],
                "e3v1_decisive_f1": e3_m["f1_score"],
                "e3v1_confusion": {"tn": e3_m["tn"], "fp": e3_m["fp"], "fn": e3_m["fn"], "tp": e3_m["tp"]},
                "stage3_coverage_pct": s3_m["coverage_pct"],
                "stage3_precision": s3_m["precision"],
                "stage3_recall": s3_m["recall"],
                "stage3_f1": s3_m["f1_score"],
                "stage3_accuracy": round(float(accuracy_score(y_test[idx], sel_pred[idx])), 4),
                "stage3_confusion": {"tn": s3_m["tn"], "fp": s3_m["fp"], "fn": s3_m["fn"], "tp": s3_m["tp"]},
            }
        )

    # Error analysis: list false negatives & false positives on test set
    test_err_rows = []
    for i in range(len(test_df)):
        if int(y_test[i]) != int(sel_pred[i]):
            r = test_df.iloc[i]
            test_err_rows.append(
                {
                    "document_id": r["document_id"],
                    "template_id": r["template_id"],
                    "eval_cohort": r["eval_cohort"],
                    "manipulation_type": r["manipulation_type"],
                    "edited_field": r["edited_field"],
                    "true_label": int(y_test[i]),
                    "pred_label": int(sel_pred[i]),
                    "pred_prob": round(float(sel_prob[i]), 4),
                }
            )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(model_test_rows).sort_values(by=["test_f1", "unseen_tmpl_f1"], ascending=False).to_csv(
        REPORTS_DIR / "phase4_test_model_comparison.csv", index=False
    )
    pd.DataFrame(cohort_rows).to_csv(REPORTS_DIR / "phase4_test_by_cohort.csv", index=False)
    pd.DataFrame(manip_rows).to_csv(REPORTS_DIR / "phase4_test_by_manipulation.csv", index=False)

    payload = {
        "selected_model": selected_bundle["model_name"],
        "selected_feature_set": selected_bundle["feature_set"],
        "selected_threshold": sel_thr,
        "overall_test_metrics": overall_m,
        "per_class_metrics": per_class_report,
        "cohort_breakdown": cohort_rows,
        "document_type_breakdown": doctype_rows,
        "manipulation_type_breakdown": manip_rows,
        "all_models_test_comparison": model_test_rows,
        "e3v1_overall_test_coverage": e3_overall_cov,
        "e3v1_vs_stage3_comparison": e3_vs_s3,
        "misclassified_test_cases": test_err_rows,
    }
    (REPORTS_DIR / "phase4_test_evaluation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== INDEPENDENT TEST EVALUATION (Stage 3 Selected Model) ===")
    print("Overall:", overall_m)
    print("\nBy Cohort:\n", pd.DataFrame(cohort_rows).to_string(index=False))
    print("\nBy Manipulation Type:\n", pd.DataFrame(manip_rows).to_string(index=False))
    print("\nE3 v1 vs Stage 3:\n", pd.DataFrame(e3_vs_s3)[["slice", "e3v1_coverage_pct", "e3v1_decisive_f1", "stage3_accuracy", "stage3_precision", "stage3_recall", "stage3_f1"]].to_string(index=False))
    return payload


if __name__ == "__main__":
    evaluate_stage3_on_test()

"""Disaggregated, document-level evaluation protocols for EduDoc E3 v2.

Implements four strictly separated evaluation cohorts so generalization is never hidden
inside one combined accuracy number:
1. familiar_institution_unseen_group
2. unseen_template
3. unseen_institution
4. external_real_world

Key invariants:
- `Inconclusive` predictions are excluded from binary classification metrics and confusion
  matrices, and reported separately via coverage and inconclusive_rate.
- Single-class / zero-denominator slices return `None` for undefined mathematical metrics.
- Multi-page documents are aggregated at the document level before computing metrics so
  pages are never double-counted as independent documents.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.v2.config import EVALUATION_PROTOCOLS
from src.v2.dataset.schema import normalize_metadata_dataframe
from src.v2.dataset.split_dataset import get_protocol_test_subset, verify_split_isolation


PROTOCOL_DESCRIPTIONS = {
    "familiar_institution_unseen_group": (
        "Institutions and templates seen during training/validation, tested strictly on "
        "unseen document_group_id and duplicate_cluster_id groups."
    ),
    "unseen_template": (
        "Templates completely withheld from training/validation to test layout generalization."
    ),
    "unseen_institution": (
        "Entire institutions/boards withheld from training/validation to detect institution memorization."
    ),
    "external_real_world": (
        "Isolated permissioned_real external evaluation cohort evaluated independently of synthetic data."
    ),
}

DEFAULT_PAGE_AGGREGATION = "conservative_any_suspicious"
VALID_PREDICTION_STATUSES = ("Genuine-looking", "Suspicious", "Inconclusive")
VALID_AUTHENTICITY_LABELS = ("genuine", "manipulated")
_PAGE_SUFFIX_RE = re.compile(r"^(?P<base>.+)_P\d+$")


def _parse_strict_binary_label(val: object, *, context: str) -> int:
    """Validate that a binary label is strictly integer 0 or 1 (never float, bool, NaN, or string)."""
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(
            f"{context}: boolean value {val!r} is not a valid binary label (expected int 0 or 1)."
        )
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        if iv in (0, 1):
            return iv
        raise ValueError(f"{context}: binary label must be 0 or 1, got {iv}.")
    raise ValueError(
        f"{context}: expected integer binary label 0 or 1, got {type(val).__name__} ({val!r})."
    )


def _parse_strict_authenticity(val: object, *, context: str) -> tuple[int, str]:
    """Normalize whitespace/case and validate authenticity strictly against {'genuine', 'manipulated'}."""
    if val is None or pd.isna(val):
        raise ValueError(
            f"{context}: missing/NaN authenticity label. Expected one of {VALID_AUTHENTICITY_LABELS}."
        )
    cleaned = str(val).strip().lower()
    if cleaned == "genuine":
        return 0, "genuine"
    if cleaned == "manipulated":
        return 1, "manipulated"
    raise ValueError(
        f"{context}: unsupported authenticity value {val!r}. Expected one of {VALID_AUTHENTICITY_LABELS}."
    )


def _validate_prediction_status_and_label(
    raw_status: object,
    raw_label: object,
    *,
    context: str,
) -> tuple[str, int | None]:
    """
    Validate prediction status against {'Genuine-looking', 'Suspicious', 'Inconclusive'}
    and enforce strict label-to-status consistency for decisive predictions.
    """
    if raw_status is None or pd.isna(raw_status) or not isinstance(raw_status, str):
        raise ValueError(
            f"{context}: prediction status must be a string in {VALID_PREDICTION_STATUSES}, got {raw_status!r}."
        )
    st = raw_status.strip()
    if st not in VALID_PREDICTION_STATUSES:
        raise ValueError(
            f"{context}: unsupported prediction status {raw_status!r}. Expected one of {VALID_PREDICTION_STATUSES}."
        )
    if st == "Inconclusive":
        return "Inconclusive", None

    parsed_label = _parse_strict_binary_label(raw_label, context=f"{context} (status={st!r})")
    if st == "Genuine-looking" and parsed_label != 0:
        raise ValueError(
            f"{context}: contradictory prediction status='Genuine-looking' with pred_label={parsed_label} (expected 0)."
        )
    if st == "Suspicious" and parsed_label != 1:
        raise ValueError(
            f"{context}: contradictory prediction status='Suspicious' with pred_label={parsed_label} (expected 1)."
        )
    return st, parsed_label


def _derive_document_key(row: pd.Series) -> str:
    """
    Map a page row to a canonical source-document key.

    All pages of one multi-page PDF share the same source document key, while distinct
    documents within a `document_group_id` (e.g., genuine original vs. manipulated twin)
    remain separate documents.
    """
    grp = str(row.get("document_group_id") or "").strip()
    rel = str(row.get("file_relpath") or "").strip()
    sha = str(row.get("sha256") or "").strip()
    auth = str(row.get("authenticity") or "").strip()
    manip = str(row.get("manipulation_type") or "").strip()
    img_id = str(row.get("image_id") or "").strip()

    if rel:
        return f"grp:{grp}|rel:{rel}|sha:{sha}|auth:{auth}|manip:{manip}"
    if sha:
        return f"grp:{grp}|sha:{sha}|auth:{auth}|manip:{manip}"

    m = _PAGE_SUFFIX_RE.match(img_id)
    page_count_raw = str(row.get("page_count") or "").strip()
    if m and (not page_count_raw or page_count_raw != "1"):
        base_id = m.group("base")
        return f"grp:{grp}|doc:{base_id}|auth:{auth}|manip:{manip}"
    return f"grp:{grp}|img:{img_id}|auth:{auth}|manip:{manip}"


def aggregate_document_predictions(
    subset_df: pd.DataFrame,
    predictions: Mapping[str, Mapping[str, object]],
    *,
    strategy: str = DEFAULT_PAGE_AGGREGATION,
) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    """
    Aggregate page-level rows and predictions to the document level.

    Supported strategy (`conservative_any_suspicious`):
    - If ANY page of a multi-page document is classified `Suspicious` (or decisive `pred_label == 1`),
      the document prediction is `Suspicious` (`pred_label = 1`).
    - Else if ANY page is `Inconclusive`, the document prediction is `Inconclusive` (`pred_label = None`).
    - Else (all pages decisively genuine), the document prediction is `Genuine-looking` (`pred_label = 0`).

    Consequence: prioritizes detecting tampering even on a single page of a multi-page transcript
    and avoids declaring a document genuine when any page failed quality/OOD screening, at the cost
    that single-page false positives or OOD pages lift document-level Suspicious/Inconclusive rates.
    """
    if strategy != DEFAULT_PAGE_AGGREGATION:
        raise ValueError(
            f"Unsupported page aggregation strategy '{strategy}'. Expected '{DEFAULT_PAGE_AGGREGATION}'."
        )
    if subset_df.empty:
        return subset_df.copy(), {}

    norm = normalize_metadata_dataframe(subset_df).reset_index(drop=True)
    if "authenticity" not in norm.columns:
        raise ValueError("Metadata table is missing required 'authenticity' column.")
    norm["authenticity"] = [
        _parse_strict_authenticity(val, context=f"Row {idx} (image_id={norm.iloc[idx].get('image_id', '')!r})")[1]
        for idx, val in enumerate(norm["authenticity"])
    ]
    work = norm.copy()
    work["_doc_key"] = [ _derive_document_key(row) for _, row in work.iterrows() ]

    doc_rows: list[dict[str, object]] = []
    doc_predictions: dict[str, dict[str, object]] = {}

    for doc_key, grp in work.groupby("_doc_key", sort=True):
        # Verify all pages of the same document share ground-truth labels & provenance.
        for col in ("authenticity", "manipulation_type", "document_type", "institution_id", "template_id", "source_type"):
            if col in grp.columns:
                distinct = {v for v in grp[col] if v}
                if len(distinct) > 1:
                    raise ValueError(
                        f"Multi-page document '{doc_key}' has conflicting '{col}' values across pages: {sorted(distinct)}"
                    )

        page_statuses: list[str] = []
        page_preds: list[int | None] = []
        for _, prow in grp.iterrows():
            img_id = str(prow["image_id"])
            if img_id not in predictions:
                raise KeyError(f"Missing prediction for image_id '{img_id}'.")
            entry = predictions[img_id]
            raw_label = entry.get("pred_label")

            if "status" in entry:
                clean_status, clean_label = _validate_prediction_status_and_label(
                    entry.get("status"),
                    raw_label,
                    context=f"Prediction for '{img_id}'",
                )
            else:
                label_int = _parse_strict_binary_label(
                    raw_label,
                    context=f"Prediction for '{img_id}' (missing status)",
                )
                clean_status = "Suspicious" if label_int == 1 else "Genuine-looking"
                clean_label = label_int

            page_statuses.append(clean_status)
            page_preds.append(clean_label)

        if any(st == "Suspicious" or lbl == 1 for st, lbl in zip(page_statuses, page_preds)):
            doc_status = "Suspicious"
            doc_label: int | None = 1
        elif any(st == "Inconclusive" for st in page_statuses):
            doc_status = "Inconclusive"
            doc_label = None
        else:
            doc_status = "Genuine-looking"
            doc_label = 0

        first = grp.iloc[0].to_dict()
        first["doc_eval_id"] = doc_key
        first["pages_evaluated"] = int(len(grp))
        first.pop("_doc_key", None)
        doc_rows.append(first)
        doc_predictions[doc_key] = {
            "pred_label": doc_label,
            "status": doc_status,
            "pages_evaluated": int(len(grp)),
        }

    return pd.DataFrame(doc_rows), doc_predictions


def compute_binary_screening_metrics(
    y_true: pd.Series | list[int],
    y_pred: pd.Series | list[int | None],
    statuses: pd.Series | list[str] | None = None,
) -> dict[str, Any]:
    """
    Compute screening metrics separating binary-evaluated performance from Inconclusive coverage.

    Rules:
    - Any sample with `status == "Inconclusive"` is excluded from `tn`, `fp`, `fn`, `tp`,
      `precision`, `recall`, `f1_score`, and `false_positive_rate`.
    - Undefined single-class or zero-denominator rates return `None` instead of misleading 0.0/1.0.
    """
    y_t = [_parse_strict_binary_label(v, context="y_true") for v in y_true]
    y_p = list(y_pred)
    if len(y_t) != len(y_p):
        raise ValueError("y_true and y_pred lengths must match.")

    if statuses is not None:
        raw_statuses = list(statuses)
        if len(raw_statuses) != len(y_t):
            raise ValueError("statuses length must match y_true.")
        has_statuses = True
    else:
        raw_statuses = [None] * len(y_t)
        has_statuses = False

    n_total = len(y_t)
    if n_total == 0:
        return {
            "n_total_documents": 0,
            "n_samples": 0,
            "n_binary_evaluated": 0,
            "n_inconclusive": 0,
            "n_genuine_evaluated": 0,
            "n_manipulated_evaluated": 0,
            "coverage_rate": 0.0,
            "coverage_pct": 0.0,
            "inconclusive_rate": 0.0,
            "class_balance_status": "empty",
            "precision": None,
            "recall": None,
            "f1_score": None,
            "false_positive_rate": None,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "tp": 0,
        }

    decided_true: list[int] = []
    decided_pred: list[int] = []
    n_inconclusive = 0

    for idx, (yt, yp, raw_st) in enumerate(zip(y_t, y_p, raw_statuses)):
        if has_statuses:
            clean_st, parsed_pred = _validate_prediction_status_and_label(
                raw_st,
                yp,
                context=f"Prediction at index {idx}",
            )
            if clean_st == "Inconclusive":
                n_inconclusive += 1
                continue
        else:
            parsed_pred = _parse_strict_binary_label(
                yp,
                context=f"Decisive prediction at index {idx}",
            )
        decided_true.append(yt)
        decided_pred.append(int(parsed_pred))

    n_binary = len(decided_true)
    coverage_rate = n_binary / n_total
    inconclusive_rate = n_inconclusive / n_total

    if n_binary == 0:
        return {
            "n_total_documents": int(n_total),
            "n_samples": int(n_total),
            "n_binary_evaluated": 0,
            "n_inconclusive": int(n_inconclusive),
            "n_genuine_evaluated": 0,
            "n_manipulated_evaluated": 0,
            "coverage_rate": round(coverage_rate, 4),
            "coverage_pct": round(coverage_rate * 100.0, 2),
            "inconclusive_rate": round(inconclusive_rate, 4),
            "class_balance_status": "all_inconclusive",
            "precision": None,
            "recall": None,
            "f1_score": None,
            "false_positive_rate": None,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "tp": 0,
        }

    tn, fp, fn, tp = confusion_matrix(decided_true, decided_pred, labels=[0, 1]).ravel()
    tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)
    n_gen_eval = tn + fp
    n_manip_eval = tp + fn

    if n_gen_eval > 0 and n_manip_eval > 0:
        balance_status = "both_classes"
    elif n_manip_eval == 0:
        balance_status = "genuine_only"
    else:
        balance_status = "manipulated_only"

    # Mathematically undefined denominators return None:
    # - FPR undefined when no negatives in decided set (fp + tn == 0).
    # - Recall undefined when no positives in decided set (tp + fn == 0).
    # - Precision undefined when no predicted positives (tp + fp == 0) OR when genuine-only?
    #   Note: when tp + fp == 0, precision = 0/0 = None. In manipulated_only slices with n_gen_eval == 0,
    #   fp is trivially 0 so precision would artificially read 1.0 even if model outputs constant 1;
    #   we return None when positives-only lacks negatives so precision is never misread as false-alarm control.
    fpr = round(float(fp / n_gen_eval), 4) if n_gen_eval > 0 else None
    recall = round(float(tp / n_manip_eval), 4) if n_manip_eval > 0 else None

    if n_gen_eval == 0:
        precision = None
        f1 = None
    else:
        precision = round(float(tp / (tp + fp)), 4) if (tp + fp) > 0 else None
        if n_manip_eval == 0:
            f1 = None
        elif (2 * tp + fp + fn) > 0:
            f1 = round(float((2 * tp) / (2 * tp + fp + fn)), 4)
        else:
            f1 = None

    return {
        "n_total_documents": int(n_total),
        "n_samples": int(n_total),
        "n_binary_evaluated": int(n_binary),
        "n_inconclusive": int(n_inconclusive),
        "n_genuine_evaluated": int(n_gen_eval),
        "n_manipulated_evaluated": int(n_manip_eval),
        "coverage_rate": round(float(coverage_rate), 4),
        "coverage_pct": round(float(coverage_rate * 100.0), 2),
        "inconclusive_rate": round(float(inconclusive_rate), 4),
        "class_balance_status": balance_status,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "false_positive_rate": fpr,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def _validate_test_protocol_tags(metadata_df: pd.DataFrame) -> None:
    norm = normalize_metadata_dataframe(metadata_df)
    if "split" not in norm.columns or "eval_protocol" not in norm.columns:
        return
    test_rows = norm[norm["split"] == "test"]
    if test_rows.empty:
        return
    bad_rows = test_rows[~test_rows["eval_protocol"].isin(EVALUATION_PROTOCOLS)]
    if not bad_rows.empty:
        bad_vals = sorted(set(bad_rows["eval_protocol"]))
        raise ValueError(
            f"Test split contains rows with missing or unsupported eval_protocol values: {bad_vals}"
        )


def evaluate_single_protocol(
    metadata_df: pd.DataFrame,
    predictions: Mapping[str, Mapping[str, object]],
    protocol: str,
    *,
    page_aggregation: str = DEFAULT_PAGE_AGGREGATION,
) -> dict[str, Any]:
    """Evaluate a single required protocol at document level; raises ValueError if empty."""
    _validate_test_protocol_tags(metadata_df)
    subset = get_protocol_test_subset(metadata_df, protocol)
    if subset.empty:
        raise ValueError(
            f"Requested evaluation protocol '{protocol}' has 0 valid test documents."
        )

    doc_df, doc_preds = aggregate_document_predictions(
        subset, predictions, strategy=page_aggregation
    )
    y_true = [
        _parse_strict_authenticity(
            v,
            context=f"Protocol '{protocol}' document '{doc_id}'",
        )[0]
        for doc_id, v in zip(doc_df["doc_eval_id"], doc_df["authenticity"])
    ]
    y_pred = [doc_preds[str(doc_id)]["pred_label"] for doc_id in doc_df["doc_eval_id"]]
    statuses = [str(doc_preds[str(doc_id)]["status"]) for doc_id in doc_df["doc_eval_id"]]

    metrics = compute_binary_screening_metrics(y_true, y_pred, statuses=statuses)
    return {
        "protocol": protocol,
        "description": PROTOCOL_DESCRIPTIONS[protocol],
        "evaluated": True,
        "evaluation_status": "valid",
        "page_aggregation": page_aggregation,
        "n_groups": int(doc_df["document_group_id"].nunique()),
        **metrics,
    }


def evaluate_protocols_separately(
    metadata_df: pd.DataFrame,
    predictions: Mapping[str, Mapping[str, object]],
    *,
    allow_empty_protocols: bool = True,
    page_aggregation: str = DEFAULT_PAGE_AGGREGATION,
) -> pd.DataFrame:
    """
    Evaluate predictions strictly separated across each of the 4 evaluation protocols.

    - Multi-page documents are evaluated as single documents via `aggregate_document_predictions`.
    - Raises ValueError if split leakage or invalid `test` eval_protocol tags exist.
    - When `allow_empty_protocols=False`, raises ValueError if any protocol has 0 test documents.
    """
    _validate_test_protocol_tags(metadata_df)
    rows: list[dict[str, Any]] = []

    for protocol in EVALUATION_PROTOCOLS:
        subset = get_protocol_test_subset(metadata_df, protocol)
        if subset.empty:
            if not allow_empty_protocols:
                raise ValueError(
                    f"Evaluation protocol '{protocol}' has 0 valid test documents."
                )
            rows.append(
                {
                    "protocol": protocol,
                    "description": PROTOCOL_DESCRIPTIONS[protocol],
                    "evaluated": False,
                    "evaluation_status": "invalid_empty_protocol",
                    "page_aggregation": page_aggregation,
                    "n_groups": 0,
                    "n_total_documents": 0,
                    "n_samples": 0,
                    "n_binary_evaluated": 0,
                    "n_inconclusive": 0,
                    "n_genuine_evaluated": 0,
                    "n_manipulated_evaluated": 0,
                    "coverage_rate": None,
                    "coverage_pct": None,
                    "inconclusive_rate": None,
                    "class_balance_status": "empty",
                    "precision": None,
                    "recall": None,
                    "f1_score": None,
                    "false_positive_rate": None,
                    "tn": 0,
                    "fp": 0,
                    "fn": 0,
                    "tp": 0,
                }
            )
            continue

        rows.append(
            evaluate_single_protocol(
                metadata_df,
                predictions,
                protocol,
                page_aggregation=page_aggregation,
            )
        )

    return pd.DataFrame(rows)


def evaluate_slice_breakdown(
    subset_df: pd.DataFrame,
    predictions: Mapping[str, Mapping[str, object]],
    slice_column: str,
    *,
    page_aggregation: str = DEFAULT_PAGE_AGGREGATION,
) -> pd.DataFrame:
    """Evaluate document-level metrics sliced by `institution_id`, `manipulation_type`, `document_type`, etc."""
    if slice_column not in subset_df.columns:
        raise ValueError(f"Column '{slice_column}' not found in dataset.")
    if subset_df.empty:
        raise ValueError("Cannot evaluate slice breakdown on an empty subset.")

    if "split" in subset_df.columns:
        leak = verify_split_isolation(subset_df)
        # Only check split isolation if subset contains mixed assigned splits
        assigned_splits = set(normalize_metadata_dataframe(subset_df)["split"]) & {"train", "validation", "test"}
        if len(assigned_splits) > 1 and leak["errors"]:
            raise ValueError(f"Split leakage detected in slice subset: {leak['errors']}")

    doc_df, doc_preds = aggregate_document_predictions(
        subset_df, predictions, strategy=page_aggregation
    )

    rows: list[dict[str, Any]] = []
    for slice_val, group in doc_df.groupby(slice_column, sort=True):
        y_true = [
            _parse_strict_authenticity(
                v,
                context=f"Slice {slice_column}={slice_val!r} document '{doc_id}'",
            )[0]
            for doc_id, v in zip(group["doc_eval_id"], group["authenticity"])
        ]
        y_pred = [doc_preds[str(doc_id)]["pred_label"] for doc_id in group["doc_eval_id"]]
        statuses = [str(doc_preds[str(doc_id)]["status"]) for doc_id in group["doc_eval_id"]]
        metrics = compute_binary_screening_metrics(y_true, y_pred, statuses=statuses)
        rows.append({slice_column: str(slice_val), **metrics})

    return pd.DataFrame(rows)

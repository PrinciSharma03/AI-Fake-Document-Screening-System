"""Dataset statistics, quality summary, and protocol readiness reporting for E3 v2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.v2.config import V2_REPORTS_DIR
from src.v2.dataset.privacy import audit_privacy
from src.v2.dataset.schema import normalize_metadata_dataframe, validate_metadata_dataframe
from src.v2.dataset.split_dataset import summarize_evaluation_protocols, verify_split_isolation


def _value_counts_dict(series: pd.Series) -> dict[str, int]:
    cleaned = series.fillna("missing").astype(str).str.strip()
    counts = cleaned.value_counts()
    return {str(k): int(v) for k, v in counts.items()}


def build_dataset_quality_report(
    df: pd.DataFrame,
    *,
    root_dir: str | Path,
    check_files: bool = True,
) -> dict[str, Any]:
    """Compute dataset quality metrics, leakage checks, and disaggregated protocol counts."""
    norm_df = normalize_metadata_dataframe(df)
    schema_report = validate_metadata_dataframe(
        norm_df,
        root_dir=root_dir,
        check_files=check_files,
    )
    privacy_report = audit_privacy(root_dir=root_dir, metadata_df=norm_df)
    split_isolation = verify_split_isolation(norm_df)
    protocol_df = summarize_evaluation_protocols(norm_df)

    dup_clusters_gt1 = 0
    if "duplicate_cluster_id" in norm_df.columns:
        non_empty_c = norm_df["duplicate_cluster_id"][norm_df["duplicate_cluster_id"] != ""]
        cluster_sizes = non_empty_c.value_counts()
        dup_clusters_gt1 = int((cluster_sizes > 1).sum())

    report: dict[str, Any] = {
        "total_rows": int(len(norm_df)),
        "unique_document_groups": int(norm_df["document_group_id"][norm_df["document_group_id"] != ""].nunique()) if "document_group_id" in norm_df.columns else 0,
        "unique_institutions": int(norm_df["institution_id"][norm_df["institution_id"] != ""].nunique()) if "institution_id" in norm_df.columns else 0,
        "unique_templates": int(norm_df["template_id"][norm_df["template_id"] != ""].nunique()) if "template_id" in norm_df.columns else 0,
        "duplicate_clusters_with_multiple_items": dup_clusters_gt1,
        "schema_valid": schema_report.valid,
        "schema_errors": schema_report.errors,
        "schema_warnings": schema_report.warnings,
        "privacy_passed": privacy_report["passed"],
        "privacy_issues": privacy_report["issues"],
        "privacy_attestation_warning": privacy_report["attestation_warning"],
        "split_isolation_errors": split_isolation["errors"],
        "counts_by_split": _value_counts_dict(norm_df["split"]) if "split" in norm_df.columns else {},
        "counts_by_source_type": _value_counts_dict(norm_df["source_type"]) if "source_type" in norm_df.columns else {},
        "counts_by_authenticity": _value_counts_dict(norm_df["authenticity"]) if "authenticity" in norm_df.columns else {},
        "counts_by_document_type": _value_counts_dict(norm_df["document_type"]) if "document_type" in norm_df.columns else {},
        "counts_by_manipulation_type": _value_counts_dict(norm_df["manipulation_type"]) if "manipulation_type" in norm_df.columns else {},
        "counts_by_image_format": _value_counts_dict(norm_df["image_format"]) if "image_format" in norm_df.columns else {},
        "counts_by_benign_transforms": _value_counts_dict(norm_df["benign_transforms"]) if "benign_transforms" in norm_df.columns else {},
        "counts_by_institution": _value_counts_dict(norm_df["institution_id"]) if "institution_id" in norm_df.columns else {},
        "evaluation_protocols": protocol_df.to_dict(orient="records"),
    }
    return report


def write_dataset_quality_reports(
    df: pd.DataFrame,
    *,
    root_dir: str | Path,
    output_dir: str | Path = V2_REPORTS_DIR,
    check_files: bool = True,
) -> tuple[Path, Path]:
    """Write JSON and Markdown dataset quality reports to reports/v2/."""
    report = build_dataset_quality_report(df, root_dir=root_dir, check_files=check_files)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "dataset_quality_report.json"
    md_path = out_dir / "dataset_quality_report.md"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# EduDoc E3 v2 Dataset Quality & Leakage Audit",
        "",
        f"- **Total rows:** {report['total_rows']}",
        f"- **Document groups:** {report['unique_document_groups']}",
        f"- **Institutions:** {report['unique_institutions']}",
        f"- **Templates:** {report['unique_templates']}",
        f"- **Multi-item duplicate/near-duplicate clusters:** {report['duplicate_clusters_with_multiple_items']}",
        f"- **Schema valid:** {report['schema_valid']}",
        f"- **Privacy & .gitignore checks passed:** {report['privacy_passed']}",
        f"- **Privacy note:** {report['privacy_attestation_warning']}",
        f"- **Split isolation errors:** {len(report['split_isolation_errors'])}",
        "",
        "## Counts by Split",
        *(f"- `{k}`: {v}" for k, v in report["counts_by_split"].items()),
        "",
        "## Counts by Source Type",
        *(f"- `{k}`: {v}" for k, v in report["counts_by_source_type"].items()),
        "",
        "## Counts by Authenticity",
        *(f"- `{k}`: {v}" for k, v in report["counts_by_authenticity"].items()),
        "",
        "## Counts by Document Type",
        *(f"- `{k}`: {v}" for k, v in report["counts_by_document_type"].items()),
        "",
        "## Counts by Manipulation Type",
        *(f"- `{k}`: {v}" for k, v in report["counts_by_manipulation_type"].items()),
        "",
        "## Counts by Image Format",
        *(f"- `{k}`: {v}" for k, v in report["counts_by_image_format"].items()),
        "",
        "## Evaluation Protocols (Kept Separate)",
        "| Protocol | Rows | Groups | Institutions | Templates | Genuine | Manipulated |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *(
            f"| `{row['protocol']}` | {row['n_rows']} | {row['n_groups']} | {row['n_institutions']} | "
            f"{row['n_templates']} | {row['n_genuine']} | {row['n_manipulated']} |"
            for row in report["evaluation_protocols"]
        ),
        "",
    ]

    if report["schema_errors"]:
        lines.extend(["## Schema Errors", *(f"- {err}" for err in report["schema_errors"]), ""])
    if report["privacy_issues"]:
        lines.extend(["## Privacy Issues", *(f"- {issue}" for issue in report["privacy_issues"]), ""])

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path

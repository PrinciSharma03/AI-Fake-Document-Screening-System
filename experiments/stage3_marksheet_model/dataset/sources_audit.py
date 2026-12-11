"""Public source audit and dataset provenance accounting for Stage 3 (marksheets only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PUBLIC_AND_SYNTHETIC_SOURCES: list[dict[str, Any]] = [
    {
        "source_id": "e3_v1_synthetic",
        "kind": "existing_project_synthetic",
        "included_in_stage3": True,
        "url_or_location": "src/data_processing/e3_generate.py (local reproducible generator; data/raw/e3/ not checked into git)",
        "license_and_permitted_use": "Project-internal synthetic data generator (no PII, fictional Northfield University)",
        "expected_image_count": 200,
        "genuine_count": 100,
        "manipulated_count": 100,
        "labels_and_annotation_format": "CSV label column (0=Genuine, 1=Manipulated), group_id MS/split groups",
        "document_types": ["university_semester"],
        "image_resolution_and_quality": "1000x1300 RGB JPEG (Q=60..90), mild scan blur sigma 0.4..1.2, Gaussian noise 2..8",
        "known_limitations": (
            "Single fictional layout (Northfield University), Arial font only, fixed bounding boxes, "
            "minimal angle (+-0.3 deg), synthetic edits (retype/paste/resample only)."
        ),
    },
    {
        "source_id": "stage3_synthetic_indian_marksheets",
        "kind": "newly_generated_synthetic",
        "included_in_stage3": True,
        "url_or_location": "experiments/stage3_marksheet_model/dataset/marksheet_generator.py",
        "license_and_permitted_use": "Project-authored synthetic marksheet generator (zero real PII; fictional student records)",
        "expected_image_count": 2400,
        "genuine_count": 1200,
        "manipulated_count": 1200,
        "labels_and_annotation_format": "Canonical CSV metadata_stage3.csv with authenticity_label (0/1), document_id, document_group_id, template_id, institution_id, manipulation_type",
        "document_types": ["class10_board", "class12_board", "university_semester", "college_result"],
        "image_resolution_and_quality": "Varied 920x1240 to 1120x1500 RGB JPEG/PNG with varied scan blur, noise, rotation, perspective/illumination, photocopy/resampling transforms",
        "known_limitations": (
            "Fully synthetic renders simulating board/university marksheets and 6 tampering mechanisms; "
            "cannot replace future permissioned real-world institution scans for final clinical calibration."
        ),
    },
    {
        "source_id": "roboflow_marksheet_detection",
        "kind": "public_candidate",
        "included_in_stage3": False,
        "url_or_location": "https://universe.roboflow.com/marksheet-detection/marksheet-detection-instant-4",
        "license_and_permitted_use": "Public Roboflow Universe dataset (field object detection); lacks explicit authenticity/tampering labels and PII verification",
        "expected_image_count": 90,
        "genuine_count": None,
        "manipulated_count": None,
        "labels_and_annotation_format": "Object-detection bounding boxes for marksheet fields (not binary genuine-vs-tampered labels)",
        "document_types": ["class10_board", "class12_board", "university_semester"],
        "image_resolution_and_quality": "Unverified mixed web-scraped report cards",
        "known_limitations": "Excluded: uncertain authenticity provenance and potential unredacted student PII; Stage 3 rule excludes uncertain labels.",
    },
    {
        "source_id": "kaggle_students_marksheet_tabular",
        "kind": "public_candidate",
        "included_in_stage3": False,
        "url_or_location": "https://www.kaggle.com/datasets/rohithmahadevan/students-marksheet-dataset",
        "license_and_permitted_use": "Public Kaggle tabular dataset (CSV scores only, no document images)",
        "expected_image_count": 0,
        "genuine_count": 0,
        "manipulated_count": 0,
        "labels_and_annotation_format": "Tabular CSV numeric scores",
        "document_types": [],
        "image_resolution_and_quality": "N/A (no images)",
        "known_limitations": "Excluded: tabular score data only, not marksheet document images.",
    },
    {
        "source_id": "generic_document_and_image_forgery_datasets",
        "kind": "public_candidate",
        "included_in_stage3": False,
        "url_or_location": "CASIA v2 / NIST16 / DeFacto / Find-It-Again Receipts / Handwritten Forgery / DocTamper general docs",
        "license_and_permitted_use": "Various research licenses; non-marksheet document types",
        "expected_image_count": None,
        "genuine_count": None,
        "manipulated_count": None,
        "labels_and_annotation_format": "Natural scenes, POS receipts, invoices, IDs, or handwritten text",
        "document_types": [],
        "image_resolution_and_quality": "Mixed non-marksheet domains",
        "known_limitations": "Strictly disallowed under Stage 3 Marksheets-Only policy (receipts, invoices, IDs, generic certificates excluded).",
    },
]


def write_source_audit_report(reports_dir: Path) -> tuple[Path, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "phase1_source_audit.json"
    md_path = reports_dir / "phase1_source_audit.md"

    json_path.write_text(json.dumps(PUBLIC_AND_SYNTHETIC_SOURCES, indent=2), encoding="utf-8")

    lines = [
        "# Stage 3 Phase 1 — Marksheet-Only Dataset Source Audit",
        "",
        "Strict domain rule: **Marksheets only** (`class10_board`, `class12_board`, `university_semester`, `college_result`).",
        "Disallowed sources (receipts, invoices, payslips, ID cards, generic certificates, unrelated forensics sets) and unverified labels are excluded.",
        "",
        "## Source Inventory",
        "",
    ]
    for src in PUBLIC_AND_SYNTHETIC_SOURCES:
        status = "INCLUDED" if src["included_in_stage3"] else "EXCLUDED"
        lines.extend(
            [
                f"### `{src['source_id']}` ({status})",
                f"- **Kind:** {src['kind']}",
                f"- **URL / Location:** {src['url_or_location']}",
                f"- **License / Permitted Use:** {src['license_and_permitted_use']}",
                f"- **Image Count:** {src['expected_image_count']} (genuine={src['genuine_count']}, manipulated={src['manipulated_count']})",
                f"- **Labels / Format:** {src['labels_and_annotation_format']}",
                f"- **Document Types:** {', '.join(src['document_types']) if src['document_types'] else 'None / Non-marksheet'}",
                f"- **Resolution & Quality:** {src['image_resolution_and_quality']}",
                f"- **Known Limitations:** {src['known_limitations']}",
                "",
            ]
        )

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path

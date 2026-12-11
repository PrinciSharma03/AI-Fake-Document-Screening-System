# Stage 3 Phase 1 — Marksheet-Only Dataset Source Audit

Strict domain rule: **Marksheets only** (`class10_board`, `class12_board`, `university_semester`, `college_result`).
Disallowed sources (receipts, invoices, payslips, ID cards, generic certificates, unrelated forensics sets) and unverified labels are excluded.

## Source Inventory

### `e3_v1_synthetic` (INCLUDED)
- **Kind:** existing_project_synthetic
- **URL / Location:** src/data_processing/e3_generate.py (local reproducible generator; data/raw/e3/ not checked into git)
- **License / Permitted Use:** Project-internal synthetic data generator (no PII, fictional Northfield University)
- **Image Count:** 200 (genuine=100, manipulated=100)
- **Labels / Format:** CSV label column (0=Genuine, 1=Manipulated), group_id MS/split groups
- **Document Types:** university_semester
- **Resolution & Quality:** 1000x1300 RGB JPEG (Q=60..90), mild scan blur sigma 0.4..1.2, Gaussian noise 2..8
- **Known Limitations:** Single fictional layout (Northfield University), Arial font only, fixed bounding boxes, minimal angle (+-0.3 deg), synthetic edits (retype/paste/resample only).

### `stage3_synthetic_indian_marksheets` (INCLUDED)
- **Kind:** newly_generated_synthetic
- **URL / Location:** experiments/stage3_marksheet_model/dataset/marksheet_generator.py
- **License / Permitted Use:** Project-authored synthetic marksheet generator (zero real PII; fictional student records)
- **Image Count:** 2400 (genuine=1200, manipulated=1200)
- **Labels / Format:** Canonical CSV metadata_stage3.csv with authenticity_label (0/1), document_id, document_group_id, template_id, institution_id, manipulation_type
- **Document Types:** class10_board, class12_board, university_semester, college_result
- **Resolution & Quality:** Varied 920x1240 to 1120x1500 RGB JPEG/PNG with varied scan blur, noise, rotation, perspective/illumination, photocopy/resampling transforms
- **Known Limitations:** Fully synthetic renders simulating board/university marksheets and 6 tampering mechanisms; cannot replace future permissioned real-world institution scans for final clinical calibration.

### `roboflow_marksheet_detection` (EXCLUDED)
- **Kind:** public_candidate
- **URL / Location:** https://universe.roboflow.com/marksheet-detection/marksheet-detection-instant-4
- **License / Permitted Use:** Public Roboflow Universe dataset (field object detection); lacks explicit authenticity/tampering labels and PII verification
- **Image Count:** 90 (genuine=None, manipulated=None)
- **Labels / Format:** Object-detection bounding boxes for marksheet fields (not binary genuine-vs-tampered labels)
- **Document Types:** class10_board, class12_board, university_semester
- **Resolution & Quality:** Unverified mixed web-scraped report cards
- **Known Limitations:** Excluded: uncertain authenticity provenance and potential unredacted student PII; Stage 3 rule excludes uncertain labels.

### `kaggle_students_marksheet_tabular` (EXCLUDED)
- **Kind:** public_candidate
- **URL / Location:** https://www.kaggle.com/datasets/rohithmahadevan/students-marksheet-dataset
- **License / Permitted Use:** Public Kaggle tabular dataset (CSV scores only, no document images)
- **Image Count:** 0 (genuine=0, manipulated=0)
- **Labels / Format:** Tabular CSV numeric scores
- **Document Types:** None / Non-marksheet
- **Resolution & Quality:** N/A (no images)
- **Known Limitations:** Excluded: tabular score data only, not marksheet document images.

### `generic_document_and_image_forgery_datasets` (EXCLUDED)
- **Kind:** public_candidate
- **URL / Location:** CASIA v2 / NIST16 / DeFacto / Find-It-Again Receipts / Handwritten Forgery / DocTamper general docs
- **License / Permitted Use:** Various research licenses; non-marksheet document types
- **Image Count:** None (genuine=None, manipulated=None)
- **Labels / Format:** Natural scenes, POS receipts, invoices, IDs, or handwritten text
- **Document Types:** None / Non-marksheet
- **Resolution & Quality:** Mixed non-marksheet domains
- **Known Limitations:** Strictly disallowed under Stage 3 Marksheets-Only policy (receipts, invoices, IDs, generic certificates excluded).

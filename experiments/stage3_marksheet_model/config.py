"""Configuration and template/split definitions for Stage 3 marksheet-only experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
STAGE3_ROOT = Path(__file__).resolve().parent

DATASET_DIR = STAGE3_ROOT / "dataset"
DATASET_DATA_DIR = DATASET_DIR / "data"
RAW_SYNTHETIC_DIR = DATASET_DATA_DIR / "synthetic_indian_marksheets"
RAW_E3V1_DIR = DATASET_DATA_DIR / "e3_v1_synthetic"
MANIFEST_PATH = DATASET_DIR / "metadata_stage3.csv"

PREPROCESSING_DIR = STAGE3_ROOT / "preprocessing"
FEATURES_DIR = STAGE3_ROOT / "features"
FEATURES_CSV_PATH = FEATURES_DIR / "stage3_features.csv"

TRAINING_DIR = STAGE3_ROOT / "training"
EVALUATION_DIR = STAGE3_ROOT / "evaluation"
MODELS_DIR = STAGE3_ROOT / "models"
REPORTS_DIR = STAGE3_ROOT / "reports"
TESTS_DIR = STAGE3_ROOT / "tests"

RANDOM_SEED = 42

ALLOWED_DOCUMENT_TYPES = (
    "class10_board",
    "class12_board",
    "university_semester",
    "college_result",
)

MANIPULATION_TYPES = (
    "none",
    "retype_patch",
    "copy_move_patch",
    "resample_jpeg_patch",
    "erase_and_overwrite",
    "brightness_contrast_splice",
    "local_sharpen_or_blur_tamper",
    # E3 v1 legacy styles kept distinct for source audit
    "e3v1_retype",
    "e3v1_paste",
    "e3v1_resample",
)


@dataclass(frozen=True)
class MarksheetTemplateSpec:
    template_id: str
    institution_id: str
    board_name: str
    subtitle: str
    document_type: str
    cohort_role: str  # "train_pool" | "val_unseen_template" | "test_unseen_template"
    size: tuple[int, int]  # (width, height)
    header_rgb: tuple[int, int, int]
    accent_rgb: tuple[int, int, int]
    paper_rgb: tuple[int, int, int]
    header_font: str
    body_font: str
    alt_font: str
    style_variant: str  # layout architecture selector


TEMPLATE_SPECS: tuple[MarksheetTemplateSpec, ...] = (
    # ---------------- TRAIN POOL TEMPLATES (8 templates across all 4 marksheet types) ----------------
    MarksheetTemplateSpec(
        template_id="tmpl_cbse10_a",
        institution_id="inst_cbse_central",
        board_name="CENTRAL BOARD OF SECONDARY EDUCATION",
        subtitle="SECONDARY SCHOOL EXAMINATION (CLASS X) - STATEMENT OF MARKS",
        document_type="class10_board",
        cohort_role="train_pool",
        size=(1000, 1360),
        header_rgb=(24, 58, 110),
        accent_rgb=(215, 226, 244),
        paper_rgb=(250, 249, 245),
        header_font="timesbd.ttf",
        body_font="arial.ttf",
        alt_font="calibri.ttf",
        style_variant="classic_board",
    ),
    MarksheetTemplateSpec(
        template_id="tmpl_state10_a",
        institution_id="inst_maharashtra_ssc",
        board_name="STATE BOARD OF SECONDARY EDUCATION",
        subtitle="SECONDARY SCHOOL CERTIFICATE (SSC - CLASS 10) MARKS STATEMENT",
        document_type="class10_board",
        cohort_role="train_pool",
        size=(1040, 1380),
        header_rgb=(75, 42, 24),
        accent_rgb=(236, 228, 212),
        paper_rgb=(251, 247, 236),
        header_font="verdanab.ttf",
        body_font="tahoma.ttf",
        alt_font="arial.ttf",
        style_variant="bordered_ledger",
    ),
    MarksheetTemplateSpec(
        template_id="tmpl_cbse12_a",
        institution_id="inst_cbse_senior",
        board_name="ALL INDIA SENIOR SECONDARY BOARD",
        subtitle="SENIOR SCHOOL CERTIFICATE EXAMINATION (CLASS XII)",
        document_type="class12_board",
        cohort_role="train_pool",
        size=(1020, 1400),
        header_rgb=(22, 82, 60),
        accent_rgb=(220, 238, 228),
        paper_rgb=(248, 250, 247),
        header_font="timesbd.ttf",
        body_font="calibri.ttf",
        alt_font="arial.ttf",
        style_variant="theory_practical",
    ),
    MarksheetTemplateSpec(
        template_id="tmpl_isc12_a",
        institution_id="inst_isc_council",
        board_name="COUNCIL FOR SENIOR SCHOOL EXAMINATIONS",
        subtitle="INDIAN SCHOOL CERTIFICATE (CLASS XII) STATEMENT OF MARKS",
        document_type="class12_board",
        cohort_role="train_pool",
        size=(960, 1320),
        header_rgb=(54, 46, 88),
        accent_rgb=(230, 226, 244),
        paper_rgb=(252, 250, 244),
        header_font="georgiab.ttf",
        body_font="times.ttf",
        alt_font="georgia.ttf",
        style_variant="classic_board",
    ),
    MarksheetTemplateSpec(
        template_id="tmpl_univ_eng_a",
        institution_id="inst_state_tech_univ",
        board_name="VISVESVARAYA INSTITUTE OF TECHNOLOGY & STUDIES",
        subtitle="B.TECH SEMESTER GRADE CARD / STATEMENT OF MARKS",
        document_type="university_semester",
        cohort_role="train_pool",
        size=(1080, 1460),
        header_rgb=(112, 28, 36),
        accent_rgb=(242, 226, 228),
        paper_rgb=(249, 248, 246),
        header_font="arialbd.ttf",
        body_font="calibri.ttf",
        alt_font="trebuc.ttf",
        style_variant="university_credits",
    ),
    MarksheetTemplateSpec(
        template_id="tmpl_univ_sci_a",
        institution_id="inst_central_univ",
        board_name="INDRAPRASTHA CENTRAL UNIVERSITY",
        subtitle="FACULTY OF SCIENCE - SEMESTER EXAMINATION MARKSHEET",
        document_type="university_semester",
        cohort_role="train_pool",
        size=(1000, 1340),
        header_rgb=(18, 78, 96),
        accent_rgb=(218, 236, 242),
        paper_rgb=(250, 251, 252),
        header_font="trebucbd.ttf",
        body_font="trebuc.ttf",
        alt_font="verdana.ttf",
        style_variant="bordered_ledger",
    ),
    MarksheetTemplateSpec(
        template_id="tmpl_coll_deg_a",
        institution_id="inst_metro_degree_college",
        board_name="ST. XAVIER AUTONOMOUS DEGREE COLLEGE",
        subtitle="UNDERGRADUATE END-SEMESTER RESULT SHEET",
        document_type="college_result",
        cohort_role="train_pool",
        size=(920, 1240),
        header_rgb=(36, 52, 74),
        accent_rgb=(224, 230, 238),
        paper_rgb=(248, 248, 246),
        header_font="arialbd.ttf",
        body_font="arial.ttf",
        alt_font="consola.ttf",
        style_variant="compact_college",
    ),
    MarksheetTemplateSpec(
        template_id="tmpl_coll_dip_a",
        institution_id="inst_state_polytechnic",
        board_name="STATE BOARD OF TECHNICAL DIPLOMA EDUCATION",
        subtitle="DIPLOMA SEMESTER EXAMINATION RESULT STATEMENT",
        document_type="college_result",
        cohort_role="train_pool",
        size=(1120, 1480),
        header_rgb=(60, 68, 76),
        accent_rgb=(232, 234, 236),
        paper_rgb=(246, 247, 248),
        header_font="tahomabd.ttf",
        body_font="tahoma.ttf",
        alt_font="arial.ttf",
        style_variant="theory_practical",
    ),
    # ---------------- VALIDATION UNSEEN TEMPLATES (2 templates) ----------------
    MarksheetTemplateSpec(
        template_id="tmpl_icse10_val",
        institution_id="inst_icse_board_val",
        board_name="NATIONAL COUNCIL FOR ACADEMIC CERTIFICATION",
        subtitle="CLASS X CERTIFICATE OF MARKS AND GRADE ASSESSMENT",
        document_type="class10_board",
        cohort_role="val_unseen_template",
        size=(980, 1330),
        header_rgb=(20, 92, 88),
        accent_rgb=(218, 240, 238),
        paper_rgb=(251, 249, 242),
        header_font="georgiab.ttf",
        body_font="cour.ttf",
        alt_font="verdana.ttf",
        style_variant="classic_board",
    ),
    MarksheetTemplateSpec(
        template_id="tmpl_univ_arts_val",
        institution_id="inst_regional_arts_univ_val",
        board_name="DECCAN UNIVERSITY OF ARTS & COMMERCE",
        subtitle="CONSOLIDATED SEMESTER STATEMENT OF MARKS",
        document_type="university_semester",
        cohort_role="val_unseen_template",
        size=(1060, 1420),
        header_rgb=(98, 36, 72),
        accent_rgb=(240, 224, 234),
        paper_rgb=(250, 247, 249),
        header_font="verdanab.ttf",
        body_font="times.ttf",
        alt_font="calibri.ttf",
        style_variant="university_credits",
    ),
    # ---------------- TEST UNSEEN TEMPLATES (2 templates, strictly held out) ----------------
    MarksheetTemplateSpec(
        template_id="tmpl_state12_test",
        institution_id="inst_southern_hsc_test",
        board_name="DIRECTORATE OF HIGHER SECONDARY EXAMINATIONS",
        subtitle="HIGHER SECONDARY (CLASS XII) OFFICIAL MARKS CERTIFICATE",
        document_type="class12_board",
        cohort_role="test_unseen_template",
        size=(1100, 1500),
        header_rgb=(128, 76, 16),
        accent_rgb=(244, 234, 214),
        paper_rgb=(252, 248, 240),
        header_font="georgiab.ttf",
        body_font="trebuc.ttf",
        alt_font="georgia.ttf",
        style_variant="theory_practical",
    ),
    MarksheetTemplateSpec(
        template_id="tmpl_coll_auto_test",
        institution_id="inst_autonomous_eng_coll_test",
        board_name="BHARATIYA AUTONOMOUS INSTITUTE OF TECHNOLOGY",
        subtitle="SEMESTER END EXAMINATION PROVISIONAL RESULT CARD",
        document_type="college_result",
        cohort_role="test_unseen_template",
        size=(940, 1280),
        header_rgb=(38, 66, 98),
        accent_rgb=(222, 232, 244),
        paper_rgb=(247, 249, 252),
        header_font="tahomabd.ttf",
        body_font="consola.ttf",
        alt_font="calibri.ttf",
        style_variant="compact_college",
    ),
)

TEMPLATE_BY_ID = {spec.template_id: spec for spec in TEMPLATE_SPECS}

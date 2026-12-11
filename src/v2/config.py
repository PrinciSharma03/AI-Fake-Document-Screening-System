"""Canonical configuration, controlled vocabularies, and paths for EduDoc E3 v2."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

# Preserved E3 v1 artifacts (read-only references; never overwritten by v2 scripts)
E3_V1_MODEL_PATH = ROOT / "models" / "screening_model.joblib"
E3_V1_BACKUP_PATH = ROOT / "models" / "backups" / "screening_model_e3_v1.joblib.bak"

# E3 v2 directory layout
V2_DATA_DIR = ROOT / "data" / "v2"
V2_RAW_DIR = V2_DATA_DIR / "raw"
V2_MANIFESTS_DIR = V2_DATA_DIR / "manifests"
V2_PROCESSED_DIR = V2_DATA_DIR / "processed"
V2_RENDERED_PAGES_DIR = V2_PROCESSED_DIR / "rendered_pages"
V2_FEATURES_DIR = V2_PROCESSED_DIR / "features_v2"
V2_MODELS_DIR = ROOT / "models" / "v2"
V2_REPORTS_DIR = ROOT / "reports" / "v2"

V2_SOURCE_DIRS = {
    "permissioned_real": V2_RAW_DIR / "permissioned_real",
    "synthetic_genuine": V2_RAW_DIR / "synthetic_genuine",
    "controlled_manipulated": V2_RAW_DIR / "controlled_manipulated",
}

DEFAULT_METADATA_PATH = V2_MANIFESTS_DIR / "metadata_v2.csv"
TEMPLATE_METADATA_PATH = V2_MANIFESTS_DIR / "metadata_v2.template.csv"

# Controlled vocabularies
SOURCE_TYPES = (
    "permissioned_real",
    "synthetic_genuine",
    "controlled_manipulated",
)

AUTHENTICITY_LABELS = (
    "genuine",
    "manipulated",
)

DOCUMENT_TYPES = (
    "semester_marksheet",
    "consolidated_transcript",
    "college_exam_result",
    "board_exam_marksheet",
)

MANIPULATION_TYPES = (
    "none",
    "marks_alteration",
    "grade_alteration",
    "name_alteration",
    "date_alteration",
    "copy_paste",
    "font_inconsistency",
    "erasure_replacement",
    "layout_alteration",
)

BENIGN_TRANSFORMS = (
    "none",
    "jpeg_recompress",
    "rotation",
    "gaussian_blur",
    "brightness_contrast",
    "rescale",
    "print_scan",
    "cropping_margin",
)

IMAGE_FORMATS = (
    "jpg",
    "jpeg",
    "png",
    "digital_pdf",
    "scanned_pdf",
)

SPLITS = (
    "train",
    "validation",
    "test",
    "unassigned",
)

EVALUATION_PROTOCOLS = (
    "familiar_institution_unseen_group",
    "unseen_template",
    "unseen_institution",
    "external_real_world",
)

REQUIRED_METADATA_COLUMNS = (
    "image_id",
    "source_id",
    "document_group_id",
    "institution_id",
    "template_id",
    "source_type",
    "authenticity",
    "manipulation_type",
    "document_type",
    "image_format",
    "resolution",
    "split",
)

AUXILIARY_METADATA_COLUMNS = (
    "file_relpath",
    "rendered_path",
    "benign_transforms",
    "page_count",
    "page_index",
    "pdf_kind",
    "dpi",
    "file_size_bytes",
    "sha256",
    "pixel_sha256",
    "phash",
    "dhash",
    "duplicate_cluster_id",
    "duplicate_status",
    "eval_protocol",
    "pii_redacted",
    "notes",
)

ALL_METADATA_COLUMNS = REQUIRED_METADATA_COLUMNS + AUXILIARY_METADATA_COLUMNS

# Ingestion & validation limits
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SUPPORTED_PDF_EXTENSIONS = {".pdf"}
SUPPORTED_EXTENSIONS = SUPPORTED_IMAGE_EXTENSIONS | SUPPORTED_PDF_EXTENSIONS

MAX_IMAGE_FILE_BYTES = 15 * 1024 * 1024
MAX_PDF_FILE_BYTES = 25 * 1024 * 1024
MAX_PDF_PAGES = 20
MIN_IMAGE_WIDTH = 200
MIN_IMAGE_HEIGHT = 200
DEFAULT_PDF_RENDER_DPI = 200
DIGITAL_PDF_MIN_TEXT_CHARS = 20
DEFAULT_PHASH_MAX_DISTANCE = 6
DEFAULT_DHASH_MAX_DISTANCE = 6
DEFAULT_REVIEW_PHASH_MAX_DISTANCE = 10
DEFAULT_REVIEW_DHASH_MAX_DISTANCE = 10
DEFAULT_VERIFY_MIN_BLOCK_NCC = 0.85
DEFAULT_VERIFY_MEAN_BLOCK_NCC = 0.93

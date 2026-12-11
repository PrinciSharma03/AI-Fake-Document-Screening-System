"""Privacy, PII detection, metadata sanitization, and .gitignore verification for E3 v2."""

from __future__ import annotations

import fnmatch
from pathlib import Path
import re
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import ExifTags, Image, ImageOps

from src.v2.config import ROOT
from src.v2.dataset.schema import normalize_metadata_dataframe


FORBIDDEN_PII_COLUMNS = frozenset(
    {
        "student_name",
        "candidate_name",
        "name",
        "father_name",
        "mother_name",
        "dob",
        "date_of_birth",
        "aadhaar",
        "aadhar",
        "pan",
        "phone",
        "mobile",
        "email",
        "address",
        "roll_no",
        "roll_number",
        "registration_no",
        "reg_no",
        "raw_ocr_text",
    }
)

REQUIRED_GITIGNORE_PATTERNS = (
    "data/v2/*",
    "data/v2/raw/permissioned_real/*",
    "!data/v2/raw/permissioned_real/.gitkeep",
    "data/v2/manifests/*",
    "reports/v2/*",
    "!reports/v2/.gitkeep",
    "models/v2/*",
    "uploads/*",
    "*.pdf",
)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+91[- ]?)?[6-9]\d{9}(?!\d)")
_AADHAAR_RE = re.compile(r"(?<!\d)\d{4}[- ]?\d{4}[- ]?\d{4}(?!\d)")
_ABS_HOME_RE = re.compile(r"(?:[A-Za-z]:\\Users\\|/Users/|/home/)[^\s'\",;]+", re.IGNORECASE)
_CAP_PERSON_NAME_RE = re.compile(r"(?:^|[/_ -])[A-Z][a-z]{2,}[_ -][A-Z][a-z]{2,}(?:$|[/_ .-])")
_LONG_DIGIT_ID_RE = re.compile(r"(?<![a-fA-F0-9])\d{8,}(?![a-fA-F0-9])")
_PII_KEYWORDS_RE = re.compile(
    r"\b(?:student|candidate|father|mother|aadhaar|aadhar|roll(?:_?no)?|dob|birth|phone|mobile|email|address)\b",
    re.IGNORECASE,
)
_OPAQUE_STEM_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{1,}$")

_SENSITIVE_PDF_KEYS = ("author", "creator", "producer", "title", "subject", "keywords")
_SENSITIVE_EXIF_NAMES = frozenset(
    {
        "Artist",
        "Copyright",
        "ImageDescription",
        "UserComment",
        "XPAuthor",
        "XPTitle",
        "XPComment",
        "XPSubject",
        "XPKeywords",
        "CameraOwnerName",
        "OwnerName",
        "GPSInfo",
    }
)
_EXIF_TAG_NAMES = {tag_id: name for tag_id, name in ExifTags.TAGS.items()}


def check_gitignore_protection(gitignore_path: str | Path = ROOT / ".gitignore") -> list[str]:
    """Verify .gitignore contains mandatory protections and un-shadowed .gitkeep exceptions."""
    path = Path(gitignore_path)
    if not path.is_file():
        return [f"Missing .gitignore file: {path}"]

    raw_lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    line_set = set(raw_lines)
    issues = [f".gitignore missing required rule: '{pat}'" for pat in REQUIRED_GITIGNORE_PATTERNS if pat not in line_set]

    # Ensure critical tracked .gitkeep / template files are not re-ignored by later wildcard rules.
    protected_exceptions = {
        "!data/v2/raw/permissioned_real/.gitkeep": "data/v2/raw/permissioned_real/.gitkeep",
        "!reports/v2/.gitkeep": "reports/v2/.gitkeep",
        "!data/v2/manifests/metadata_v2.template.csv": "data/v2/manifests/metadata_v2.template.csv",
    }
    for exc_rule, rel_target in protected_exceptions.items():
        if exc_rule not in raw_lines:
            continue
        exc_idx = raw_lines.index(exc_rule)
        for later_rule in raw_lines[exc_idx + 1 :]:
            if later_rule.startswith("!"):
                continue
            if fnmatch.fnmatch(rel_target, later_rule) or (
                later_rule.startswith("*") and later_rule.endswith("*") and later_rule.strip("*") in rel_target
            ):
                issues.append(
                    f".gitignore ordering conflict: rule '{later_rule}' appears after '{exc_rule}' "
                    f"and re-ignores '{rel_target}'."
                )

    return issues


def check_identifier_text(
    text: str,
    *,
    field_name: str,
    require_opaque_stem: bool = False,
) -> list[str]:
    """Inspect a filename, path, or metadata note string for likely PII or non-opaque student names."""
    if not text or not str(text).strip():
        return []
    val = str(text).strip()
    findings: list[str] = []

    if _ABS_HOME_RE.search(val):
        findings.append(f"Field '{field_name}' exposes local user home directory path.")
    if _EMAIL_RE.search(val):
        findings.append(f"Field '{field_name}' appears to contain an email address.")
    if _PHONE_RE.search(val):
        findings.append(f"Field '{field_name}' appears to contain a phone number.")
    if _AADHAAR_RE.search(val):
        findings.append(f"Field '{field_name}' appears to contain a 12-digit ID/Aadhaar pattern.")
    if _PII_KEYWORDS_RE.search(val):
        findings.append(f"Field '{field_name}' contains sensitive PII keyword(s).")
    if _LONG_DIGIT_ID_RE.search(val):
        findings.append(f"Field '{field_name}' contains an 8+ digit numeric identifier.")

    if require_opaque_stem:
        stem = Path(val).stem
        if _CAP_PERSON_NAME_RE.search(stem) or " " in stem or not _OPAQUE_STEM_RE.match(stem):
            findings.append(
                f"Filename in '{field_name}' ('{Path(val).name}') is not an opaque lowercase ID."
            )

    return findings


def inspect_file_metadata_pii(file_path: str | Path) -> list[str]:
    """
    Inspect embedded PDF Info/XMP metadata or image EXIF/info tags for personal identifiers.

    Does not modify the source file.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found for metadata inspection: {path}")

    ext = path.suffix.lower()
    flags: list[str] = []

    if ext == ".pdf":
        import pymupdf

        doc = pymupdf.open(path)
        try:
            meta = doc.metadata or {}
            for key in _SENSITIVE_PDF_KEYS:
                val = str(meta.get(key) or "").strip()
                if val:
                    flags.append(f"PDF metadata field '{key}' is non-empty.")
                    flags.extend(check_identifier_text(val, field_name=f"pdf.{key}"))
            xml_meta = (doc.get_xml_metadata() or "").strip()
            if xml_meta:
                flags.append("PDF contains embedded XMP XML metadata.")
                flags.extend(check_identifier_text(xml_meta, field_name="pdf.xmp"))
        finally:
            doc.close()
    elif ext in {".jpg", ".jpeg", ".png"}:
        with Image.open(path) as img:
            exif = img.getexif()
            if exif:
                for tag_id, val in exif.items():
                    tag_name = _EXIF_TAG_NAMES.get(tag_id, str(tag_id))
                    if tag_name in _SENSITIVE_EXIF_NAMES and str(val).strip():
                        flags.append(f"Image EXIF tag '{tag_name}' is populated.")
                        if isinstance(val, (str, bytes)):
                            text_val = val.decode("utf-8", errors="ignore") if isinstance(val, bytes) else val
                            flags.extend(check_identifier_text(text_val, field_name=f"exif.{tag_name}"))
                try:
                    gps_ifd = exif.get_ifd(0x8825)
                    if gps_ifd:
                        flags.append("Image EXIF contains GPS location IFD (0x8825).")
                except Exception:
                    pass
            for info_key in ("Author", "Description", "Comment", "XML:com.adobe.xmp", "Raw profile type exif"):
                if info_key in img.info and str(img.info[info_key]).strip():
                    flags.append(f"Image info chunk '{info_key}' is populated.")
                    if isinstance(img.info[info_key], str):
                        flags.extend(check_identifier_text(img.info[info_key], field_name=f"img.info.{info_key}"))

    return sorted(set(flags))


def create_sanitized_copy(source_path: str | Path, dest_path: str | Path) -> Path:
    """
    Create a metadata-stripped copy of an image or PDF without altering the original file.

    Note: stripping container metadata (EXIF/XMP/PDF Info) does NOT remove PII drawn
    inside document text or pixel content.
    """
    src = Path(source_path)
    dst = Path(dest_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source file not found: {src}")
    if src.resolve() == dst.resolve():
        raise ValueError("Destination path must differ from source path; originals must remain untouched.")

    dst.parent.mkdir(parents=True, exist_ok=True)
    ext = src.suffix.lower()

    if ext in {".jpg", ".jpeg", ".png"}:
        with Image.open(src) as img:
            transposed = ImageOps.exif_transpose(img).convert("RGB")
            clean_arr = np.asarray(transposed, dtype=np.uint8)
        clean_img = Image.fromarray(clean_arr)
        if ext in {".jpg", ".jpeg"}:
            clean_img.save(dst, format="JPEG", quality=95)
        else:
            clean_img.save(dst, format="PNG")
        return dst

    if ext == ".pdf":
        import pymupdf

        doc = pymupdf.open(src)
        try:
            doc.set_metadata({})
            if hasattr(doc, "del_xml_metadata"):
                doc.del_xml_metadata()
            doc.save(dst, garbage=4, deflate=True)
        finally:
            doc.close()
        return dst

    raise ValueError(f"Unsupported format for sanitization copy: {ext}")


def check_metadata_privacy(
    df: pd.DataFrame,
    *,
    require_redacted_flag_for_real: bool = True,
) -> list[str]:
    """
    Ensure metadata manifests omit PII columns/values and require explicit `pii_redacted=true`
    attestation for every `permissioned_real` record.
    """
    issues: list[str] = []
    norm_df = normalize_metadata_dataframe(df).reset_index(drop=True)
    lower_cols = {str(col).strip().lower(): col for col in norm_df.columns}

    found_pii = sorted(FORBIDDEN_PII_COLUMNS & set(lower_cols.keys()))
    if found_pii:
        issues.append(
            f"Metadata contains forbidden PII / text columns {[lower_cols[c] for c in found_pii]}. "
            "Strip student identifiers before storing manifests."
        )

    is_real_col = norm_df["source_type"] == "permissioned_real" if "source_type" in norm_df.columns else pd.Series(False, index=norm_df.index)

    if require_redacted_flag_for_real and is_real_col.any():
        if "pii_redacted" not in norm_df.columns:
            issues.append(
                f"{int(is_real_col.sum())} permissioned_real rows present, but required 'pii_redacted' column is missing."
            )
        else:
            real_rows = norm_df[is_real_col]
            unconfirmed = real_rows[
                real_rows["pii_redacted"].str.lower() != "true"
            ]
            if not unconfirmed.empty:
                issues.append(
                    f"{len(unconfirmed)} permissioned_real rows do not explicitly confirm pii_redacted=true."
                )

    for idx, row in norm_df.iterrows():
        img_id = str(row.get("image_id") or f"row_{idx}")
        is_real = bool(is_real_col.iloc[idx]) if len(is_real_col) == len(norm_df) else False
        for col in ("file_relpath", "rendered_path", "notes", "image_id", "source_id"):
            if col not in norm_df.columns:
                continue
            raw_val = row.get(col)
            if pd.isna(raw_val) or not str(raw_val).strip():
                continue
            require_opaque = is_real and col in {"file_relpath", "rendered_path"}
            for msg in check_identifier_text(
                str(raw_val),
                field_name=f"{col}[{img_id}]",
                require_opaque_stem=require_opaque,
            ):
                issues.append(msg)

    return issues


def check_report_privacy(report_path: str | Path) -> list[str]:
    """Scan a generated report file for exposed local user paths or identifier patterns."""
    path = Path(report_path)
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8", errors="ignore")
    return check_identifier_text(text, field_name=path.name, require_opaque_stem=False)


def audit_privacy(
    *,
    root_dir: str | Path = ROOT,
    metadata_df: pd.DataFrame | None = None,
    extra_sensitive_paths: Iterable[str | Path] = (),
    inspect_files: bool = False,
    report_paths: Iterable[str | Path] = (),
) -> dict[str, object]:
    """Run privacy, .gitignore, metadata, and optional embedded-file checks."""
    root_path = Path(root_dir)
    issues = check_gitignore_protection(root_path / ".gitignore")

    if metadata_df is not None:
        issues.extend(check_metadata_privacy(metadata_df))
        if inspect_files and "file_relpath" in metadata_df.columns:
            for _, row in metadata_df.iterrows():
                rel = str(row.get("file_relpath") or "").strip()
                if not rel:
                    continue
                candidate = Path(rel) if Path(rel).is_absolute() else root_path / rel
                if candidate.is_file():
                    for flag in inspect_file_metadata_pii(candidate):
                        issues.append(f"{candidate.name}: {flag}")

    for rel in extra_sensitive_paths:
        p = Path(rel)
        if p.is_absolute():
            issues.append(f"Absolute local path recorded (prefer project-relative paths): {p}")
        if p.is_file():
            for flag in inspect_file_metadata_pii(p):
                issues.append(f"{p.name}: {flag}")

    for rep in report_paths:
        issues.extend(check_report_privacy(rep))

    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "attestation_warning": (
            "Metadata flag pii_redacted='true' records operator attestation only and does NOT prove "
            "that visual/OCR PII has been removed from document pixels or text."
        ),
    }

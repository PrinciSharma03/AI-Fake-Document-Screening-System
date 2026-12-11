"""Canonical metadata normalization and schema validation rules for EduDoc E3 v2."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from typing import Iterable

import numpy as np
import pandas as pd

from src.v2.config import (
    AUTHENTICITY_LABELS,
    BENIGN_TRANSFORMS,
    DOCUMENT_TYPES,
    EVALUATION_PROTOCOLS,
    IMAGE_FORMATS,
    MANIPULATION_TYPES,
    REQUIRED_METADATA_COLUMNS,
    ROOT,
    SOURCE_TYPES,
    SPLITS,
)


RESOLUTION_PATTERN = re.compile(r"^[1-9]\d*x[1-9]\d*$")

IDENTIFIER_COLUMNS = (
    "image_id",
    "source_id",
    "document_group_id",
    "institution_id",
    "template_id",
    "duplicate_cluster_id",
)

STRING_NORMALIZE_COLUMNS = (
    *IDENTIFIER_COLUMNS,
    "source_type",
    "authenticity",
    "manipulation_type",
    "document_type",
    "image_format",
    "resolution",
    "split",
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
    "duplicate_status",
    "eval_protocol",
    "pii_redacted",
    "notes",
)

VALID_EVAL_PROTOCOLS_IN_MANIFEST = set(EVALUATION_PROTOCOLS) | {
    "train",
    "validation",
    "unassigned",
}

FORMAT_EXTENSION_MAP = {
    "jpg": {".jpg", ".jpeg"},
    "jpeg": {".jpg", ".jpeg"},
    "png": {".png"},
    "digital_pdf": {".pdf"},
    "scanned_pdf": {".pdf"},
}

FORMAT_PDF_KIND_MAP = {
    "jpg": {"none"},
    "jpeg": {"none"},
    "png": {"none"},
    "digital_pdf": {"digital_text", "hybrid"},
    "scanned_pdf": {"scanned_raster"},
}


@dataclass
class ValidationReport:
    valid: bool
    row_count: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def raise_for_errors(self) -> None:
        if not self.valid:
            joined = "\n - ".join(self.errors)
            raise ValueError(
                f"E3 v2 metadata validation failed ({len(self.errors)} errors):\n - {joined}"
            )


def _is_missing(value: object) -> bool:
    if value is None or pd.isna(value):
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return False


def _parse_benign_transforms(raw_val: object) -> list[str]:
    if _is_missing(raw_val):
        return ["none"]
    parts = [part.strip() for part in str(raw_val).split("|") if part.strip()]
    return parts or ["none"]


def normalize_metadata_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a copy of `df` with whitespace stripped from all identifier and string columns.

    Whitespace-only strings become empty strings `""` (or `pd.NA` when already null),
    ensuring grouping, duplicate detection, and split checks never treat `'GRP_1 '` and
    `'GRP_1'` as distinct IDs.
    """
    norm = df.copy()
    for col in STRING_NORMALIZE_COLUMNS:
        if col not in norm.columns:
            continue
        norm[col] = norm[col].apply(
            lambda v: "" if (v is None or pd.isna(v)) else str(v).strip()
        )
    return norm


def _parse_positive_int(raw_val: object, *, allow_missing: bool = True) -> int | None:
    if isinstance(raw_val, (bool, np.bool_)):
        raise ValueError(f"Expected positive integer, got boolean {raw_val!r}")
    if raw_val is None or pd.isna(raw_val):
        if allow_missing:
            return None
        raise ValueError("Expected positive integer, got missing/NaN")
    if isinstance(raw_val, (int, np.integer)):
        parsed = int(raw_val)
        if parsed <= 0:
            raise ValueError(f"Expected positive integer >= 1, got {parsed}")
        return parsed
    if isinstance(raw_val, (float, np.floating)):
        fval = float(raw_val)
        if not math.isfinite(fval):
            raise ValueError(f"Expected finite positive integer, got {raw_val!r}")
        if not fval.is_integer():
            raise ValueError(f"Expected integer value, got non-integral float {fval!r}")
        parsed = int(fval)
        if parsed <= 0:
            raise ValueError(f"Expected positive integer >= 1, got {parsed}")
        return parsed

    text = str(raw_val).strip()
    if not text:
        if allow_missing:
            return None
        raise ValueError("Expected positive integer, got blank value")
    # Accept plain unsigned integer strings or integral float strings caused by pandas NaN promotion (e.g. "2.0").
    if re.fullmatch(r"\d+", text):
        parsed = int(text)
    elif re.fullmatch(r"\d+\.0+", text):
        parsed = int(text.split(".", 1)[0])
    else:
        raise ValueError(f"Expected positive integer, got '{text}'")
    if parsed <= 0:
        raise ValueError(f"Expected positive integer >= 1, got {parsed}")
    return parsed


def _validate_and_resolve_contained_path(
    raw_path: str,
    *,
    root_path: Path,
    allowed_roots: tuple[Path, ...] = (),
    field_name: str,
) -> tuple[Path | None, str | None]:
    """
    Validate that `raw_path` has no traversal segments and resolves inside `root_path`
    (or an explicitly approved root such as internal staging directories).

    Applies identically regardless of `check_files` so disabling file-existence checks
    never bypasses path-safety guarantees.
    """
    text = raw_path.strip()
    if "\x00" in text:
        return None, f"unsafe {field_name} containing null byte"

    segments = [seg for seg in re.split(r"[\\/]+", text) if seg]
    if ".." in segments:
        return None, f"path traversal ('..') is forbidden in {field_name}: '{text}'"

    win_path = PureWindowsPath(text)
    posix_path = PurePosixPath(text)

    if win_path.drive:
        if os.name != "nt":
            return None, f"Windows drive/UNC path is outside permitted root in {field_name}: '{text}'"
        native = Path(text)
        if not native.is_absolute():
            return None, f"drive-relative path is forbidden in {field_name}: '{text}'"
        resolved_candidate = native.resolve(strict=False)
    elif text.startswith("\\\\") or (os.name == "nt" and text.startswith("/")):
        return None, f"rooted/UNC path outside permitted root is forbidden in {field_name}: '{text}'"
    elif Path(text).is_absolute() or posix_path.is_absolute():
        resolved_candidate = Path(text).resolve(strict=False)
    else:
        clean_parts = [seg for seg in segments if seg != "."]
        if not clean_parts:
            return None, f"invalid empty relative path in {field_name}: '{text}'"
        resolved_root = root_path.resolve(strict=False)
        resolved_candidate = resolved_root.joinpath(*clean_parts).resolve(strict=False)

    permitted_roots = (root_path.resolve(strict=False), *(p.resolve(strict=False) for p in allowed_roots))
    if not any(resolved_candidate.is_relative_to(base) for base in permitted_roots):
        return (
            None,
            f"{field_name} resolves outside permitted root '{root_path}': '{text}' -> '{resolved_candidate}'",
        )
    return resolved_candidate, None


def validate_metadata_dataframe(
    df: pd.DataFrame,
    *,
    root_dir: str | Path = ROOT,
    check_files: bool = True,
    unseen_institutions: Iterable[str] = (),
    unseen_templates: Iterable[str] = (),
    allowed_rendered_roots: Iterable[str | Path] = (),
) -> ValidationReport:
    """
    Normalize identifiers and validate E3 v2 schema, compatibility rules, formats,
    page metadata, and split leakage.
    """
    errors: list[str] = []
    warnings: list[str] = []
    root_path = Path(root_dir)

    missing_cols = [col for col in REQUIRED_METADATA_COLUMNS if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")
        return ValidationReport(valid=False, row_count=len(df), errors=errors, warnings=warnings)

    if df.empty:
        errors.append("Metadata table contains 0 rows.")
        return ValidationReport(valid=False, row_count=0, errors=errors, warnings=warnings)

    raw_df = df.reset_index(drop=True)
    norm_df = normalize_metadata_dataframe(raw_df)

    # 1. Null / blank checks on required columns
    for col in REQUIRED_METADATA_COLUMNS:
        bad_mask = norm_df[col].apply(_is_missing)
        if bad_mask.any():
            bad_rows = norm_df.index[bad_mask].tolist()[:10]
            errors.append(f"Required column '{col}' has missing or blank values at rows {bad_rows}.")

    # 2. Unique image_id after whitespace normalization
    non_empty_ids = norm_df[~norm_df["image_id"].apply(_is_missing)]["image_id"]
    dup_ids = non_empty_ids[non_empty_ids.duplicated()].unique().tolist()
    if dup_ids:
        errors.append(
            f"Duplicate 'image_id' values found after whitespace normalization: {dup_ids[:10]}"
        )

    # 3. Controlled vocabularies
    vocab_checks = {
        "source_type": set(SOURCE_TYPES),
        "authenticity": set(AUTHENTICITY_LABELS),
        "manipulation_type": set(MANIPULATION_TYPES),
        "document_type": set(DOCUMENT_TYPES),
        "image_format": set(IMAGE_FORMATS),
        "split": set(SPLITS),
    }
    for col, allowed in vocab_checks.items():
        vals = {str(v) for v in norm_df[col] if not _is_missing(v)}
        invalid = sorted(vals - allowed)
        if invalid:
            errors.append(f"Invalid values in '{col}': {invalid}. Allowed: {sorted(allowed)}")

    if "eval_protocol" in norm_df.columns:
        proto_vals = {str(v) for v in norm_df["eval_protocol"] if not _is_missing(v)}
        bad_protos = sorted(proto_vals - VALID_EVAL_PROTOCOLS_IN_MANIFEST)
        if bad_protos:
            errors.append(
                f"Invalid values in 'eval_protocol': {bad_protos}. "
                f"Allowed: {sorted(VALID_EVAL_PROTOCOLS_IN_MANIFEST)}"
            )

    # 4. Row-level compatibility, benign transform, format/extension, page, and file checks
    valid_benign = set(BENIGN_TRANSFORMS)
    has_relpath = "file_relpath" in norm_df.columns
    has_benign = "benign_transforms" in norm_df.columns
    has_eval_proto = "eval_protocol" in norm_df.columns
    has_pdf_kind = "pdf_kind" in norm_df.columns
    has_page_count = "page_count" in norm_df.columns
    has_page_index = "page_index" in norm_df.columns
    has_dpi = "dpi" in norm_df.columns
    extra_rendered_roots = tuple(Path(p) for p in allowed_rendered_roots)

    if (norm_df["split"] == "test").any() and not has_eval_proto:
        errors.append(
            "Metadata table contains rows with split='test' but is missing required 'eval_protocol' column."
        )
    if check_files and norm_df["image_format"].isin({"digital_pdf", "scanned_pdf"}).any() and "rendered_path" not in norm_df.columns:
        errors.append(
            "Metadata table contains PDF rows ('digital_pdf'/'scanned_pdf') with check_files=True but is missing required 'rendered_path' column."
        )

    # Track per-source-file page_count consistency and duplicate page_index rows
    source_page_counts: dict[str, set[int]] = {}
    seen_pdf_pages: dict[tuple[str, int], str] = {}

    for idx, row in norm_df.iterrows():
        img_id = row.get("image_id") or f"row_{idx}"
        auth = str(row["authenticity"])
        manip = str(row["manipulation_type"])
        src_type = str(row["source_type"])
        img_fmt = str(row["image_format"])
        res = str(row["resolution"])
        split_val = str(row["split"])

        # Source type / authenticity / manipulation_type compatibility matrix:
        # - synthetic_genuine: strictly genuine + manipulation_type == "none"
        # - controlled_manipulated: strictly manipulated + manipulation_type != "none"
        # - permissioned_real: genuine ("none") or verified real-world manipulated (!= "none")
        if src_type == "synthetic_genuine" and auth == "manipulated":
            errors.append(
                f"Row '{img_id}': source_type='synthetic_genuine' cannot have authenticity='manipulated'."
            )
        if src_type == "controlled_manipulated" and auth == "genuine":
            errors.append(
                f"Row '{img_id}': source_type='controlled_manipulated' cannot have authenticity='genuine'."
            )
        if auth == "genuine" and manip and manip != "none":
            errors.append(
                f"Row '{img_id}': authenticity='genuine' cannot have manipulation_type='{manip}'."
            )
        elif auth == "manipulated" and manip == "none":
            errors.append(
                f"Row '{img_id}': authenticity='manipulated' must specify a non-'none' manipulation_type."
            )

        # Benign transforms
        if has_benign:
            transforms = _parse_benign_transforms(row.get("benign_transforms"))
            bad_transforms = [t for t in transforms if t not in valid_benign]
            if bad_transforms:
                errors.append(
                    f"Row '{img_id}': unknown benign_transforms {bad_transforms}. Allowed: {sorted(valid_benign)}"
                )
            if len(transforms) > 1 and "none" in transforms:
                warnings.append(
                    f"Row '{img_id}': benign_transforms contains 'none' alongside other transforms: {transforms}."
                )

        # Resolution format
        if res and not RESOLUTION_PATTERN.match(res):
            errors.append(
                f"Row '{img_id}': invalid resolution '{res}' (expected WxH e.g. 1000x1300)."
            )

        # eval_protocol vs split and source_type consistency
        if has_eval_proto:
            proto = str(row.get("eval_protocol") or "")
            if split_val == "test":
                if not proto or proto not in EVALUATION_PROTOCOLS:
                    errors.append(
                        f"Row '{img_id}': split='test' must have eval_protocol in {EVALUATION_PROTOCOLS}, got '{proto or '<empty>'}'."
                    )
            elif proto and split_val in {"train", "validation", "unassigned"} and proto != split_val:
                errors.append(
                    f"Row '{img_id}': split='{split_val}' conflicts with eval_protocol='{proto}'."
                )
            if proto == "external_real_world" and src_type == "synthetic_genuine":
                errors.append(
                    f"Row '{img_id}': source_type='synthetic_genuine' cannot be assigned eval_protocol='external_real_world'."
                )

        # Format vs extension & pdf_kind consistency
        rel_val = str(row.get("file_relpath") or "") if has_relpath else ""
        if rel_val and img_fmt in FORMAT_EXTENSION_MAP:
            ext = Path(rel_val).suffix.lower()
            allowed_exts = FORMAT_EXTENSION_MAP[img_fmt]
            if ext not in allowed_exts:
                errors.append(
                    f"Row '{img_id}': image_format='{img_fmt}' is inconsistent with file extension '{ext or '<none>'}' ({rel_val})."
                )

        if has_pdf_kind:
            pdf_kind = str(row.get("pdf_kind") or "")
            if pdf_kind and img_fmt in FORMAT_PDF_KIND_MAP:
                allowed_kinds = FORMAT_PDF_KIND_MAP[img_fmt]
                if pdf_kind not in allowed_kinds:
                    errors.append(
                        f"Row '{img_id}': pdf_kind='{pdf_kind}' is inconsistent with image_format='{img_fmt}' (expected {sorted(allowed_kinds)})."
                    )

        # Page metadata validation (inspect original raw cell if numeric/bool/NaN was present)
        raw_pc = raw_df["page_count"].iloc[idx] if has_page_count else row.get("page_count")
        raw_pi = raw_df["page_index"].iloc[idx] if has_page_index else row.get("page_index")
        raw_dpi = raw_df["dpi"].iloc[idx] if has_dpi else row.get("dpi")
        is_pdf_fmt = img_fmt in {"digital_pdf", "scanned_pdf"}

        parsed_pc: int | None = None
        parsed_pi: int | None = None
        if has_page_count:
            try:
                parsed_pc = _parse_positive_int(raw_pc, allow_missing=not (is_pdf_fmt and has_page_index))
            except ValueError as exc:
                errors.append(f"Row '{img_id}': invalid page_count ({exc}).")
        if has_page_index:
            try:
                parsed_pi = _parse_positive_int(raw_pi, allow_missing=not (is_pdf_fmt and has_page_count))
            except ValueError as exc:
                errors.append(f"Row '{img_id}': invalid page_index ({exc}).")

        if parsed_pc is not None and parsed_pi is not None and parsed_pi > parsed_pc:
            errors.append(
                f"Row '{img_id}': page_index ({parsed_pi}) exceeds page_count ({parsed_pc})."
            )
        if img_fmt in {"jpg", "jpeg", "png"}:
            if parsed_pc is not None and parsed_pc != 1:
                errors.append(
                    f"Row '{img_id}': single-image format '{img_fmt}' must have page_count=1, got {parsed_pc}."
                )
            if parsed_pi is not None and parsed_pi != 1:
                errors.append(
                    f"Row '{img_id}': single-image format '{img_fmt}' must have page_index=1, got {parsed_pi}."
                )

        if parsed_pc is not None and rel_val:
            source_page_counts.setdefault(rel_val, set()).add(parsed_pc)
        if is_pdf_fmt and parsed_pi is not None and rel_val:
            page_key = (rel_val, parsed_pi)
            if page_key in seen_pdf_pages:
                errors.append(
                    f"Row '{img_id}': duplicate page_index={parsed_pi} for PDF '{rel_val}' (already registered on '{seen_pdf_pages[page_key]}')."
                )
            else:
                seen_pdf_pages[page_key] = img_id

        if has_dpi:
            try:
                _parse_positive_int(raw_dpi, allow_missing=True)
            except ValueError as exc:
                errors.append(f"Row '{img_id}': invalid dpi ({exc}).")

        # Path containment (enforced for both check_files=True and check_files=False) and file existence
        resolved_source: Path | None = None
        if not _is_missing(rel_val):
            resolved_source, path_err = _validate_and_resolve_contained_path(
                rel_val,
                root_path=root_path,
                field_name="file_relpath",
            )
            if path_err:
                errors.append(f"Row '{img_id}': {path_err}")

        ren_val = str(row.get("rendered_path") or "") if "rendered_path" in norm_df.columns else ""
        resolved_rendered: Path | None = None
        if not _is_missing(ren_val):
            resolved_rendered, ren_err = _validate_and_resolve_contained_path(
                ren_val,
                root_path=root_path,
                allowed_roots=extra_rendered_roots,
                field_name="rendered_path",
            )
            if ren_err:
                errors.append(f"Row '{img_id}': {ren_err}")

        if check_files:
            if not has_relpath or _is_missing(rel_val):
                errors.append(f"Row '{img_id}': missing 'file_relpath' when check_files=True.")
            elif resolved_source is not None and not resolved_source.is_file():
                errors.append(f"Row '{img_id}': file does not exist on disk: {resolved_source}")

            if is_pdf_fmt and "rendered_path" in norm_df.columns:
                if _is_missing(ren_val):
                    errors.append(
                        f"Row '{img_id}': missing 'rendered_path' for PDF format '{img_fmt}' when check_files=True."
                    )
                elif resolved_rendered is not None and not resolved_rendered.is_file():
                    errors.append(
                        f"Row '{img_id}': rendered page file does not exist on disk: {resolved_rendered}"
                    )

    for src_file, pc_set in source_page_counts.items():
        if len(pc_set) > 1:
            errors.append(
                f"File '{src_file}' has inconsistent page_count values across page rows: {sorted(pc_set)}."
            )

    # 5. Document group consistency (run on normalized non-empty document_group_id)
    non_empty_grp_df = norm_df[~norm_df["document_group_id"].apply(_is_missing)]
    if not non_empty_grp_df.empty:
        for col in ("institution_id", "template_id", "document_type"):
            inconsistent = non_empty_grp_df.groupby("document_group_id")[col].nunique(dropna=True)
            bad_groups = inconsistent[inconsistent > 1].index.tolist()
            if bad_groups:
                errors.append(
                    f"Document groups {bad_groups[:10]} mix multiple values of '{col}'."
                )

    # 6. Split leakage checks across assigned rows (exclude 'unassigned') using normalized IDs
    assigned = norm_df[norm_df["split"].isin(["train", "validation", "test"])].copy()
    if not assigned.empty:
        grp_assigned = assigned[~assigned["document_group_id"].apply(_is_missing)]
        if not grp_assigned.empty:
            grp_splits = grp_assigned.groupby("document_group_id")["split"].nunique()
            leaked_groups = grp_splits[grp_splits > 1].index.tolist()
            if leaked_groups:
                errors.append(
                    f"Group split leakage detected: document_group_id(s) {leaked_groups[:10]} appear in multiple splits."
                )

        if "duplicate_cluster_id" in assigned.columns:
            non_empty_clusters = assigned[~assigned["duplicate_cluster_id"].apply(_is_missing)]
            if not non_empty_clusters.empty:
                cl_splits = non_empty_clusters.groupby("duplicate_cluster_id")["split"].nunique()
                leaked_clusters = cl_splits[cl_splits > 1].index.tolist()
                if leaked_clusters:
                    errors.append(
                        f"Near-duplicate split leakage detected: duplicate_cluster_id(s) {leaked_clusters[:10]} appear in multiple splits."
                    )

        held_inst = {str(x).strip() for x in unseen_institutions if str(x).strip()}
        if held_inst:
            leaked_inst = assigned[
                assigned["institution_id"].isin(held_inst) & (assigned["split"] != "test")
            ]["institution_id"].unique().tolist()
            if leaked_inst:
                errors.append(f"Held-out institution(s) leaked outside 'test': {leaked_inst}")

        held_tmpl = {str(x).strip() for x in unseen_templates if str(x).strip()}
        if held_tmpl:
            leaked_tmpl = assigned[
                assigned["template_id"].isin(held_tmpl) & (assigned["split"] != "test")
            ]["template_id"].unique().tolist()
            if leaked_tmpl:
                errors.append(f"Held-out template(s) leaked outside 'test': {leaked_tmpl}")

    return ValidationReport(
        valid=len(errors) == 0,
        row_count=len(norm_df),
        errors=errors,
        warnings=warnings,
    )


def validate_metadata_csv(
    csv_path: str | Path,
    *,
    root_dir: str | Path = ROOT,
    check_files: bool = True,
    unseen_institutions: Iterable[str] = (),
    unseen_templates: Iterable[str] = (),
) -> tuple[pd.DataFrame, ValidationReport]:
    """Load, normalize, and validate an E3 v2 metadata CSV file."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=True)
    report = validate_metadata_dataframe(
        df,
        root_dir=root_dir,
        check_files=check_files,
        unseen_institutions=unseen_institutions,
        unseen_templates=unseen_templates,
    )
    return normalize_metadata_dataframe(df), report

"""Transactional ingestion-to-manifest registration utility for EduDoc E3 v2."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Iterable

import pandas as pd

from src.v2.config import (
    ALL_METADATA_COLUMNS,
    DEFAULT_METADATA_PATH,
    DEFAULT_PDF_RENDER_DPI,
    ROOT,
    V2_RENDERED_PAGES_DIR,
)
from src.v2.dataset.dataset_report import write_dataset_quality_reports
from src.v2.dataset.deduplicate import (
    assign_duplicate_clusters,
    compute_dhash,
    compute_local_block_similarity,
    compute_phash,
    compute_pixel_sha256,
    hamming_distance,
)
from src.v2.dataset.schema import normalize_metadata_dataframe, validate_metadata_dataframe
from src.v2.ingestion.document_loader import ingest_document


_PAGE_SUFFIX_RE = re.compile(r"^(?P<base>.+)_P\d+$")


def _extract_base_id(image_id: str) -> str:
    m = _PAGE_SUFFIX_RE.match(image_id)
    return m.group("base") if m else image_id


def _resolve_unique_base_id(
    explicit_id: str | None,
    sha256: str,
    page_count: int,
    reserved_ids: set[str],
    reserved_base_ids: set[str],
    on_default_id_collision: str,
) -> str:
    """Resolve a collision-free base ID before any rendered files are committed."""
    def _would_collide(candidate: str) -> bool:
        if candidate in reserved_base_ids or candidate in reserved_ids:
            return True
        if any(f"{candidate}_P{p:03d}" in reserved_ids for p in range(1, page_count + 1)):
            return True
        prefix = f"{candidate}_P"
        if any(rid.startswith(prefix) and rid[len(prefix) :].isdigit() for rid in reserved_ids):
            return True
        return False

    if explicit_id is not None and str(explicit_id).strip():
        clean = str(explicit_id).strip()
        if _would_collide(clean):
            raise ValueError(
                f"Duplicate explicit image_id / base_id '{clean}' collides with batch or existing manifest records."
            )
        return clean

    default_base = f"DOC_{sha256[:12]}"
    if not _would_collide(default_base):
        return default_base

    if on_default_id_collision == "error":
        raise ValueError(
            f"Default image_id '{default_base}' collides with an existing or duplicate record."
        )
    if on_default_id_collision != "disambiguate":
        raise ValueError(
            f"Unsupported on_default_id_collision mode '{on_default_id_collision}'."
        )

    counter = 2
    while True:
        candidate = f"{default_base}_{counter:02d}"
        if not _would_collide(candidate):
            return candidate
        counter += 1


def _link_new_rows_to_existing_clusters(
    existing_df: pd.DataFrame,
    new_df: pd.DataFrame,
    staged_rasters: dict[str, Path],
    root_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Assign duplicate clusters to `new_df` while preserving every existing `duplicate_cluster_id`
    and updating joined existing members' `duplicate_status` consistently to `confirmed_duplicate`.
    """
    new_clustered, _ = assign_duplicate_clusters(
        new_df,
        root_dir=root_path,
        recompute_missing_hashes=False,
        preserve_existing_clusters=False,
    )
    if existing_df.empty:
        return existing_df.copy(), new_clustered

    existing_norm = normalize_metadata_dataframe(existing_df).copy()
    if "duplicate_cluster_id" not in existing_norm.columns:
        return existing_norm, new_clustered
    if "duplicate_status" not in existing_norm.columns:
        existing_norm["duplicate_status"] = ""

    # Map existing confirmed identifiers -> existing duplicate_cluster_id without changing existing cluster IDs.
    sha_to_cid: dict[str, str] = {}
    px_to_cid: dict[str, str] = {}
    for _, erow in existing_norm.iterrows():
        cid = str(erow.get("duplicate_cluster_id") or "")
        if not cid:
            continue
        sha = str(erow.get("sha256") or "")
        px = str(erow.get("pixel_sha256") or "")
        if sha and sha not in sha_to_cid:
            sha_to_cid[sha] = cid
        if px and px not in px_to_cid:
            px_to_cid[px] = cid

    remapped_clusters: dict[str, str] = {}
    for idx, nrow in new_clustered.iterrows():
        old_cid = str(nrow["duplicate_cluster_id"])
        sha = str(nrow.get("sha256") or "")
        px = str(nrow.get("pixel_sha256") or "")
        matched_cid = sha_to_cid.get(sha) or px_to_cid.get(px)

        if not matched_cid:
            # Check verified perceptual near-duplicate against existing rows with rasters.
            n_img_id = str(nrow["image_id"])
            n_raster = staged_rasters.get(n_img_id)
            if n_raster is None and str(nrow.get("file_relpath") or ""):
                cand = Path(str(nrow["file_relpath"]))
                n_raster = cand if cand.is_absolute() else root_path / cand
            n_ph = str(nrow.get("phash") or "")
            n_dh = str(nrow.get("dhash") or "")
            if n_raster is not None and n_raster.is_file() and n_ph and n_dh:
                for _, erow in existing_norm.iterrows():
                    ecid = str(erow.get("duplicate_cluster_id") or "")
                    e_ph = str(erow.get("phash") or "")
                    e_dh = str(erow.get("dhash") or "")
                    if not (ecid and e_ph and e_dh):
                        continue
                    if hamming_distance(n_ph, e_ph) <= 6 and hamming_distance(n_dh, e_dh) <= 6:
                        e_raster = None
                        for col in ("rendered_path", "file_relpath"):
                            rv = str(erow.get(col) or "")
                            if rv:
                                cp = Path(rv) if Path(rv).is_absolute() else root_path / rv
                                if cp.is_file() and cp.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                                    e_raster = cp
                                    break
                        if e_raster is not None:
                            min_ncc, mean_ncc, _ = compute_local_block_similarity(n_raster, e_raster)
                            if min_ncc >= 0.85 and mean_ncc >= 0.93:
                                matched_cid = ecid
                                break

        if matched_cid:
            if old_cid in remapped_clusters and remapped_clusters[old_cid] != matched_cid:
                raise ValueError(
                    f"New duplicate cluster '{old_cid}' conflicts with multiple existing clusters: "
                    f"{remapped_clusters[old_cid]} vs {matched_cid}."
                )
            remapped_clusters[old_cid] = matched_cid

    joined_existing_cids: set[str] = set(remapped_clusters.values())
    for idx, nrow in new_clustered.iterrows():
        old_cid = str(nrow["duplicate_cluster_id"])
        if old_cid in remapped_clusters:
            new_clustered.at[idx, "duplicate_cluster_id"] = remapped_clusters[old_cid]
            new_clustered.at[idx, "duplicate_status"] = "confirmed_duplicate"

    if joined_existing_cids:
        mask = existing_norm["duplicate_cluster_id"].isin(joined_existing_cids)
        existing_norm.loc[mask, "duplicate_status"] = "confirmed_duplicate"

    return existing_norm, new_clustered


def register_documents_to_manifest(
    records: Iterable[dict[str, object]],
    *,
    root_dir: str | Path = ROOT,
    render_output_dir: str | Path = V2_RENDERED_PAGES_DIR,
    dpi: int = DEFAULT_PDF_RENDER_DPI,
    existing_manifest_df: pd.DataFrame | None = None,
    output_manifest_path: str | Path | None = None,
    on_default_id_collision: str = "disambiguate",
) -> pd.DataFrame:
    """
    Transactionally validate, ingest, render, and register documents into canonical E3 v2 records.

    Guarantees:
    - Original source documents are never modified.
    - All validation, unique-ID generation, and duplicate checks complete against staged outputs
      BEFORE committing any rendered PNGs or manifest file updates.
    - On any error, all staged artifacts and partial commits from this call are rolled back,
      leaving pre-existing files and manifest records untouched.
    """
    root_path = Path(root_dir)
    final_render_root = Path(render_output_dir)
    manifest_out = Path(output_manifest_path) if output_manifest_path is not None else None

    if existing_manifest_df is not None:
        existing_df = normalize_metadata_dataframe(existing_manifest_df)
    elif manifest_out is not None and manifest_out.is_file():
        existing_df = normalize_metadata_dataframe(pd.read_csv(manifest_out, dtype=str, keep_default_na=True))
    else:
        existing_df = pd.DataFrame(columns=list(ALL_METADATA_COLUMNS))

    records_list = list(records)
    if not records_list:
        raise ValueError("Cannot register an empty batch of document records.")

    required_input_fields = (
        "source_id",
        "document_group_id",
        "institution_id",
        "template_id",
        "source_type",
        "authenticity",
        "manipulation_type",
        "document_type",
        "file_path",
    )

    # Pre-validate input fields before touching disk or rendering PDFs.
    for idx, item in enumerate(records_list, start=1):
        missing = [
            field
            for field in required_input_fields
            if not str(item.get(field, "") or "").strip()
        ]
        if missing:
            raise ValueError(
                f"Record #{idx} missing required provenance/label fields: {missing}"
            )

    reserved_ids: set[str] = set()
    reserved_base_ids: set[str] = set()
    if not existing_df.empty and "image_id" in existing_df.columns:
        reserved_ids = {str(v).strip() for v in existing_df["image_id"] if str(v).strip()}
        reserved_base_ids = {_extract_base_id(rid) for rid in reserved_ids}

    staged_to_final: list[tuple[Path, Path]] = []
    staged_rasters_by_id: dict[str, Path] = {}
    new_rows: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="edudoc_manifest_stage_") as stage_root:
        stage_dir = Path(stage_root)

        for idx, item in enumerate(records_list, start=1):
            raw_path = Path(str(item["file_path"]).strip())
            abs_path = raw_path if raw_path.is_absolute() else root_path / raw_path

            rec_stage_dir = stage_dir / f"rec_{idx:05d}"
            ingestion = ingest_document(
                abs_path,
                render_output_dir=rec_stage_dir,
                dpi=dpi,
                save_rendered_pages=True,
                overwrite_existing=False,
            )

            explicit_id = item.get("image_id")
            explicit_clean = str(explicit_id).strip() if explicit_id is not None and str(explicit_id).strip() else None
            base_id = _resolve_unique_base_id(
                explicit_clean,
                ingestion.sha256,
                ingestion.page_count,
                reserved_ids,
                reserved_base_ids,
                on_default_id_collision,
            )
            reserved_base_ids.add(base_id)

            try:
                file_relpath = str(abs_path.resolve().relative_to(root_path.resolve())).replace("\\", "/")
            except ValueError:
                file_relpath = str(abs_path)

            benign = str(item.get("benign_transforms") or "none").strip()
            split_val = str(item.get("split") or "unassigned").strip()
            eval_proto = str(item.get("eval_protocol") or split_val).strip()
            pii_redacted = str(item.get("pii_redacted") or "").strip()
            notes = str(item.get("notes") or "").strip()

            for page in ingestion.pages:
                page_id = base_id if ingestion.page_count == 1 else f"{base_id}_P{page.page_index:03d}"
                reserved_ids.add(page_id)

                staged_path = Path(page.rendered_path) if page.rendered_path else None
                raster_for_hash = staged_path if staged_path is not None else abs_path
                phash = compute_phash(raster_for_hash)
                dhash = compute_dhash(raster_for_hash)
                pixel_sha256 = compute_pixel_sha256(raster_for_hash)

                rendered_rel = ""
                if staged_path is not None:
                    # Include resolved unique base_id in final filename so collision-disambiguated
                    # duplicates never overwrite an existing document's rendered page.
                    final_target = final_render_root / f"{base_id}_p{page.page_index:03d}.png"
                    if final_target.exists() or any(dst == final_target for _, dst in staged_to_final):
                        raise FileExistsError(
                            f"Rendered target already exists and will not be overwritten: {final_target}"
                        )
                    staged_to_final.append((staged_path, final_target))
                    staged_rasters_by_id[page_id] = staged_path
                    try:
                        rendered_rel = str(final_target.resolve().relative_to(root_path.resolve())).replace("\\", "/")
                    except ValueError:
                        rendered_rel = str(final_target)

                new_rows.append(
                    {
                        "image_id": page_id,
                        "source_id": str(item["source_id"]).strip(),
                        "document_group_id": str(item["document_group_id"]).strip(),
                        "institution_id": str(item["institution_id"]).strip(),
                        "template_id": str(item["template_id"]).strip(),
                        "source_type": str(item["source_type"]).strip(),
                        "authenticity": str(item["authenticity"]).strip(),
                        "manipulation_type": str(item["manipulation_type"]).strip(),
                        "document_type": str(item["document_type"]).strip(),
                        "image_format": ingestion.image_format,
                        "resolution": page.resolution,
                        "split": split_val,
                        "file_relpath": file_relpath,
                        "rendered_path": rendered_rel,
                        "benign_transforms": benign,
                        "page_count": str(ingestion.page_count),
                        "page_index": str(page.page_index),
                        "pdf_kind": ingestion.pdf_kind,
                        "dpi": str(page.dpi) if page.dpi is not None else "",
                        "file_size_bytes": str(ingestion.file_size_bytes),
                        "sha256": ingestion.sha256,
                        "pixel_sha256": pixel_sha256,
                        "phash": phash,
                        "dhash": dhash,
                        "duplicate_cluster_id": "",
                        "duplicate_status": "",
                        "eval_protocol": eval_proto,
                        "pii_redacted": pii_redacted,
                        "notes": notes,
                    }
                )

        new_df = pd.DataFrame(new_rows)
        for col in ALL_METADATA_COLUMNS:
            if col not in new_df.columns:
                new_df[col] = ""
        new_df = new_df[list(ALL_METADATA_COLUMNS)]

        # Run duplicate linking & schema validation BEFORE committing any rendered files to disk.
        updated_existing_df, new_df = _link_new_rows_to_existing_clusters(
            existing_df,
            new_df,
            staged_rasters_by_id,
            root_path,
        )
        validation_new_df = new_df.copy()
        for r_idx, r_row in validation_new_df.iterrows():
            rid = str(r_row["image_id"])
            if rid in staged_rasters_by_id:
                validation_new_df.at[r_idx, "rendered_path"] = str(staged_rasters_by_id[rid])

        if updated_existing_df.empty:
            combined_df = new_df
            validation_df = validation_new_df
        else:
            for col in ALL_METADATA_COLUMNS:
                if col not in updated_existing_df.columns:
                    updated_existing_df[col] = ""
            combined_df = pd.concat(
                [updated_existing_df[list(ALL_METADATA_COLUMNS)], new_df],
                ignore_index=True,
            )
            validation_df = pd.concat(
                [updated_existing_df[list(ALL_METADATA_COLUMNS)], validation_new_df],
                ignore_index=True,
            )

        report = validate_metadata_dataframe(
            validation_df,
            root_dir=root_path,
            check_files=True,
            allowed_rendered_roots=(stage_dir, final_render_root),
        )
        report.raise_for_errors()

        # Commit phase: move rendered pages and optionally update manifest file atomically.
        committed_files: list[Path] = []
        render_root_existed = final_render_root.exists()
        try:
            if staged_to_final:
                final_render_root.mkdir(parents=True, exist_ok=True)
                for staged_path, final_target in staged_to_final:
                    if final_target.exists():
                        raise FileExistsError(
                            f"Refusing to overwrite pre-existing rendered file: {final_target}"
                        )
                    shutil.copy2(staged_path, final_target)
                    committed_files.append(final_target)

            if manifest_out is not None:
                manifest_out.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_csv_name = tempfile.mkstemp(
                    prefix=".tmp_manifest_",
                    suffix=".csv",
                    dir=str(manifest_out.parent),
                )
                os.close(fd)
                tmp_csv_path = Path(tmp_csv_name)
                try:
                    combined_df.to_csv(tmp_csv_path, index=False)
                    os.replace(tmp_csv_path, manifest_out)
                except Exception:
                    if tmp_csv_path.exists():
                        tmp_csv_path.unlink()
                    raise
        except Exception:
            for cf in committed_files:
                try:
                    if cf.exists():
                        cf.unlink()
                except OSError:
                    pass
            if not render_root_existed and final_render_root.exists():
                try:
                    if not any(final_render_root.iterdir()):
                        final_render_root.rmdir()
                except OSError:
                    pass
            raise

    return combined_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate an E3 v2 metadata manifest and generate quality reports.")
    parser.add_argument(
        "--manifest",
        default=str(DEFAULT_METADATA_PATH),
        help="Path to metadata_v2.csv",
    )
    parser.add_argument(
        "--skip-file-check",
        action="store_true",
        help="Validate CSV schema without checking files on disk.",
    )
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Metadata manifest not found: {manifest_path}")

    df = pd.read_csv(manifest_path, dtype=str, keep_default_na=True)
    report = validate_metadata_dataframe(
        df,
        root_dir=ROOT,
        check_files=not args.skip_file_check,
    )
    json_path, md_path = write_dataset_quality_reports(
        df,
        root_dir=ROOT,
        check_files=not args.skip_file_check,
    )
    print(f"Validation valid={report.valid} | rows={report.row_count}")
    print(f"Reports written: {json_path} and {md_path}")
    report.raise_for_errors()


if __name__ == "__main__":
    main()

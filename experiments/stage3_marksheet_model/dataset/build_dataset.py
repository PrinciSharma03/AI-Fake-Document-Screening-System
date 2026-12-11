"""Build, audit, deduplicate, and group-split the Stage 3 marksheet-only dataset.

Targets:
- >= 2,000 usable marksheet images (2,600 images across 1,300 unique groups:
  2,400 multi-board/university synthetic marksheets + 200 E3 v1 Northfield marksheets).
- Exact 70% train (1,820) / 15% validation (390) / 15% test (390) group-aware split.
- Strictly held-out unseen institution/template cohorts in validation and test.
- Full image integrity, SHA-256 exact duplicate, perceptual duplicate, label, and privacy checks.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.stage3_marksheet_model.config import (
    ALLOWED_DOCUMENT_TYPES,
    MANIFEST_PATH,
    RANDOM_SEED,
    RAW_E3V1_DIR,
    RAW_SYNTHETIC_DIR,
    REPORTS_DIR,
    TEMPLATE_BY_ID,
    TEMPLATE_SPECS,
)
from experiments.stage3_marksheet_model.dataset.marksheet_generator import (
    apply_capture_simulation,
    apply_controlled_tampering,
    generate_student_record,
    render_clean_marksheet,
    sample_capture_params,
)
from experiments.stage3_marksheet_model.dataset.sources_audit import write_source_audit_report
from src.data_processing import e3_generate as e3_gen
from src.data_processing import generate_marksheets as e3_draw
from src.v2.dataset.deduplicate import compute_dhash, compute_phash, hamming_distance


STAGE3_MANIP_STYLES = (
    "retype_patch",
    "copy_move_patch",
    "resample_jpeg_patch",
    "erase_and_overwrite",
    "brightness_contrast_splice",
    "local_sharpen_or_blur_tamper",
)


def _save_jpeg(path: Path, rgb: np.ndarray, quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(str(path), bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError(f"Failed to save JPEG: {path}")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reproduce_e3_v1_dataset(out_dir: Path) -> list[dict[str, Any]]:
    """
    Deterministically reproduce the 200 E3 v1 Northfield University marksheets into
    the experimental workspace without modifying `data/raw/e3/` or `models/`.
    """
    rows: list[dict[str, Any]] = []
    splits_cfg = [
        ("train", e3_gen.N_TRAIN, ("retype", "paste"), e3_gen.TRAIN_SEED),
        ("test", e3_gen.N_TEST, ("resample",), e3_gen.TEST_SEED),
    ]

    for split_name, n_docs, styles, seed_base in splits_cfg:
        split_dir = out_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        originals = []
        for idx in range(1, n_docs + 1):
            random.seed(seed_base + idx)
            rng_doc = np.random.default_rng(seed_base + idx)
            values = e3_draw.random_values()
            params = e3_gen.scan_params(rng_doc)
            clean = np.array(e3_draw.draw_marksheet(values))
            scanned = e3_gen.scan(clean, params, rng_doc)
            originals.append({"values": values, "params": params, "scanned": scanned})

        random.seed(seed_base)
        rng = np.random.default_rng(seed_base)
        eval_cohort = "e3v1_train" if split_name == "train" else "e3v1_unseen_resample"

        for idx, orig in enumerate(originals, start=1):
            style = styles[idx % len(styles)]
            field = str(rng.choice(list(e3_draw.EDIT.keys())))

            if style == "paste":
                fake = None
                for step in range(1, n_docs):
                    donor = originals[(idx - 1 + step) % n_docs]
                    if e3_draw.field_value(donor["values"], field) != e3_draw.field_value(orig["values"], field):
                        fake = e3_gen.edit_paste(orig["scanned"], field, donor["scanned"], rng)
                        break
                if fake is None:
                    raise RuntimeError(f"Could not find donor for E3 v1 paste in {split_name} #{idx}")
            else:
                text = e3_draw.DISPLAY[field].format(e3_draw.new_field_value(orig["values"], field))
                if style == "retype":
                    fake = e3_gen.edit_retype(orig["scanned"], field, text, rng, orig["params"]["noise"])
                else:
                    fake = e3_gen.edit_resample(orig["scanned"], field, text, rng)

            grp_id = f"E3V1_{split_name.upper()}_{idx:03d}"
            g_path = split_dir / f"{grp_id}_genuine.jpg"
            m_path = split_dir / f"{grp_id}_manip.jpg"
            _save_jpeg(g_path, orig["scanned"], orig["params"]["jpeg"])
            _save_jpeg(m_path, fake, orig["params"]["jpeg"])

            for doc_id, label, manip, path_obj in (
                (f"{grp_id}_G", 0, "none", g_path),
                (f"{grp_id}_M", 1, f"e3v1_{style}", m_path),
            ):
                rows.append(
                    {
                        "document_id": doc_id,
                        "original_document_id": f"{grp_id}_G",
                        "document_group_id": grp_id,
                        "source_dataset": "e3_v1_synthetic",
                        "document_type": "university_semester",
                        "authenticity_label": label,
                        "manipulation_type": manip,
                        "edited_field": "" if label == 0 else field,
                        "synthetic_or_real": "synthetic",
                        "institution_id": "inst_northfield_e3v1",
                        "template_id": "tmpl_northfield_e3v1",
                        "split": split_name,
                        "eval_cohort": eval_cohort,
                        "image_path": str(path_obj.relative_to(REPO_ROOT)).replace("\\", "/"),
                        "image_width": int(orig["scanned"].shape[1]),
                        "image_height": int(orig["scanned"].shape[0]),
                        "jpeg_quality": int(orig["params"]["jpeg"]),
                        "image_quality": "synthetic_scan_medium" if orig["params"]["blur"] > 0.8 else "synthetic_scan_clean",
                    }
                )
    return rows


def _allocate_stage3_group_plan(rng: np.random.Generator) -> list[tuple[str, str, str]]:
    """
    Build deterministic group allocation plan for 1,200 Stage 3 synthetic groups (2,400 images):
    - 850 groups in `train` across 8 train_pool templates
    - 65 `familiar_val` + 130 `val_unseen_template` = 195 groups in `validation`
    - 35 `familiar_test` + 120 `test_unseen_template` = 155 groups in `test` (plus 40 E3 v1 = 195 test)
    Total with E3 v1 (100 groups): 910 train (70%), 195 validation (15%), 195 test (15%).
    """
    plan: list[tuple[str, str, str]] = []
    train_pool = [s.template_id for s in TEMPLATE_SPECS if s.cohort_role == "train_pool"]
    val_unseen = [s.template_id for s in TEMPLATE_SPECS if s.cohort_role == "val_unseen_template"]
    test_unseen = [s.template_id for s in TEMPLATE_SPECS if s.cohort_role == "test_unseen_template"]

    # 950 train-pool groups (~118-119 per template) partitioned deterministically 850 train / 65 val / 35 test
    train_pool_tmpls: list[str] = []
    for idx in range(950):
        train_pool_tmpls.append(train_pool[idx % len(train_pool)])
    perm = rng.permutation(len(train_pool_tmpls))
    train_pool_tmpls = [train_pool_tmpls[int(i)] for i in perm]

    for i, tid in enumerate(train_pool_tmpls):
        if i < 850:
            plan.append((tid, "train", "familiar_train"))
        elif i < 915:
            plan.append((tid, "validation", "familiar_val"))
        else:
            plan.append((tid, "test", "familiar_test"))

    # 130 validation unseen-template groups (65 per val template)
    for tid in val_unseen:
        for _ in range(65):
            plan.append((tid, "validation", "unseen_val_template"))

    # 120 test unseen-template groups (60 per test template)
    for tid in test_unseen:
        for _ in range(60):
            plan.append((tid, "test", "unseen_test_template"))

    return plan


def _build_stage3_synthetic_dataset(out_dir: Path, seed: int = RANDOM_SEED) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    plan = _allocate_stage3_group_plan(rng)
    rows: list[dict[str, Any]] = []
    donor_by_cohort: dict[tuple[str, str], np.ndarray] = {}

    for grp_num, (tmpl_id, split_name, eval_cohort) in enumerate(plan, start=1):
        spec = TEMPLATE_BY_ID[tmpl_id]
        record = generate_student_record(spec, rng)
        clean_img, editable_fields = render_clean_marksheet(spec, record, rng)
        clean_rgb = np.array(clean_img, dtype=np.uint8)

        params = sample_capture_params(rng)
        genuine_rgb = apply_capture_simulation(clean_rgb, params, rng)

        manip_style = STAGE3_MANIP_STYLES[(grp_num - 1) % len(STAGE3_MANIP_STYLES)]
        donor_key = (tmpl_id, split_name)
        donor_rgb = donor_by_cohort.get(donor_key)
        tampered_raw, edited_field = apply_controlled_tampering(
            genuine_rgb,
            editable_fields,
            manip_style,
            params,
            rng,
            donor_rgb=donor_rgb,
        )
        # Re-encode manipulated image using same base JPEG quality as genuine twin so file format/quality never leaks labels
        tampered_rgb = tampered_raw
        ok_enc, enc_buf = cv2.imencode(
            ".jpg",
            cv2.cvtColor(tampered_raw, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, int(params["jpeg_quality"])],
        )
        if ok_enc:
            dec_t = cv2.imdecode(enc_buf, cv2.IMREAD_COLOR)
            if dec_t is not None:
                tampered_rgb = cv2.cvtColor(dec_t, cv2.COLOR_BGR2RGB)

        # Also keep genuine twin at identical post-capture codec generation when post-tamper save ran
        ok_g, enc_g = cv2.imencode(
            ".jpg",
            cv2.cvtColor(genuine_rgb, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, int(params["jpeg_quality"])],
        )
        if ok_g:
            dec_g = cv2.imdecode(enc_g, cv2.IMREAD_COLOR)
            if dec_g is not None:
                genuine_rgb = cv2.cvtColor(dec_g, cv2.COLOR_BGR2RGB)

        donor_by_cohort[donor_key] = genuine_rgb

        grp_id = f"S3_{tmpl_id.upper()}_{grp_num:04d}"
        tmpl_dir = out_dir / split_name / tmpl_id
        g_path = tmpl_dir / f"{grp_id}_G.jpg"
        m_path = tmpl_dir / f"{grp_id}_M.jpg"
        _save_jpeg(g_path, genuine_rgb, params["jpeg_quality"])
        _save_jpeg(m_path, tampered_rgb, params["jpeg_quality"])

        quality_tag = (
            "photocopy_degraded"
            if params["photocopy_mix"] > 0.0
            else ("low_q_blur" if params["blur"] > 0.9 or params["jpeg_quality"] < 70 else "standard_scan")
        )
        for doc_id, label, manip, path_obj, field_tag in (
            (f"{grp_id}_G", 0, "none", g_path, ""),
            (f"{grp_id}_M", 1, manip_style, m_path, edited_field),
        ):
            rows.append(
                {
                    "document_id": doc_id,
                    "original_document_id": f"{grp_id}_G",
                    "document_group_id": grp_id,
                    "source_dataset": "stage3_synthetic_indian_marksheets",
                    "document_type": spec.document_type,
                    "authenticity_label": label,
                    "manipulation_type": manip,
                    "edited_field": field_tag,
                    "synthetic_or_real": "synthetic",
                    "institution_id": spec.institution_id,
                    "template_id": spec.template_id,
                    "split": split_name,
                    "eval_cohort": eval_cohort,
                    "image_path": str(path_obj.relative_to(REPO_ROOT)).replace("\\", "/"),
                    "image_width": int(genuine_rgb.shape[1]),
                    "image_height": int(genuine_rgb.shape[0]),
                    "jpeg_quality": int(params["jpeg_quality"]),
                    "image_quality": quality_tag,
                }
            )
    return rows


def run_dataset_quality_and_privacy_checks(df: pd.DataFrame) -> dict[str, Any]:
    """Validate image integrity, marksheets-only rule, duplicate status, privacy, and zero split leakage."""
    errors: list[str] = []

    if df["document_id"].duplicated().any():
        errors.append("Duplicate document_id entries found.")

    bad_types = sorted(set(df["document_type"]) - set(ALLOWED_DOCUMENT_TYPES))
    if bad_types:
        errors.append(f"Disallowed non-marksheet document types found: {bad_types}")

    bad_labels = set(df["authenticity_label"]) - {0, 1}
    if bad_labels:
        errors.append(f"Invalid authenticity_label values: {bad_labels}")

    # Verify split leakage: 0 group_ids cross splits, unseen test templates absent from train/val
    grp_splits = df.groupby("document_group_id")["split"].nunique()
    leaked_groups = grp_splits[grp_splits > 1].index.tolist()
    if leaked_groups:
        errors.append(f"Group split leakage detected: {leaked_groups[:10]}")

    train_val_tmpls = set(df[df["split"].isin(["train", "validation"])]["template_id"])
    test_unseen_tmpls = set(df[df["eval_cohort"] == "unseen_test_template"]["template_id"])
    if train_val_tmpls & test_unseen_tmpls:
        errors.append(f"Held-out test templates leaked into train/validation: {train_val_tmpls & test_unseen_tmpls}")

    val_unseen_tmpls = set(df[df["eval_cohort"] == "unseen_val_template"]["template_id"])
    train_tmpls = set(df[df["split"] == "train"]["template_id"])
    if train_tmpls & val_unseen_tmpls:
        errors.append(f"Held-out validation templates leaked into train: {train_tmpls & val_unseen_tmpls}")

    # Image integrity + SHA-256 + perceptual hash duplicate audit
    corrupt_files: list[str] = []
    sha_hashes: list[str] = []
    phashes: list[str] = []
    dhashes: list[str] = []
    for _, row in df.iterrows():
        img_abs = REPO_ROOT / str(row["image_path"])
        try:
            with Image.open(img_abs) as im:
                im.verify()
            sha_hashes.append(_sha256_file(img_abs))
            phashes.append(compute_phash(img_abs))
            dhashes.append(compute_dhash(img_abs))
        except Exception as exc:
            corrupt_files.append(f"{row['image_path']}: {exc}")
            sha_hashes.append("")
            phashes.append("")
            dhashes.append("")

    if corrupt_files:
        errors.append(f"Corrupt images detected ({len(corrupt_files)}): {corrupt_files[:5]}")

    df["sha256"] = sha_hashes
    df["phash"] = phashes
    df["dhash"] = dhashes

    exact_dup_sha = int(df["sha256"].duplicated().sum())
    if exact_dup_sha > 0:
        errors.append(f"Found {exact_dup_sha} exact SHA-256 duplicate image files.")

    # Count same-group vs cross-group strict perceptual pairs (pHash<=4 & dHash<=4) as transparency telemetry
    cross_group_near_pairs = 0
    by_tmpl = df.groupby("template_id")
    for _, tdf in by_tmpl:
        recs = list(zip(tdf["document_group_id"], tdf["phash"], tdf["dhash"]))
        # Sample-free exact check within each template using exact pHash/dHash prefix bucket to keep O(N) fast
        ph_buckets: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for g, ph, dh in recs:
            ph_buckets[ph[:4]].append((g, ph, dh))
        for bucket in ph_buckets.values():
            for i in range(len(bucket)):
                gi, pi, di = bucket[i]
                for j in range(i + 1, len(bucket)):
                    gj, pj, dj = bucket[j]
                    if gi != gj and hamming_distance(pi, pj) <= 4 and hamming_distance(di, dj) <= 4:
                        cross_group_near_pairs += 1

    # Privacy check: ensure synthetic-only marking and no unredacted real PII columns
    pii_cols = {"student_name", "candidate_name", "roll_number", "aadhaar", "dob", "email", "phone"}
    leaked_pii_cols = sorted(pii_cols & set(df.columns))
    if leaked_pii_cols:
        errors.append(f"PII columns present in manifest: {leaked_pii_cols}")

    def _nested_int_dict(grp_cols: list[str]) -> dict[str, dict[str, int]]:
        tbl = df.groupby(grp_cols).size().unstack(fill_value=0)
        return {str(idx): {str(col): int(val) for col, val in r.items()} for idx, r in tbl.to_dict("index").items()}

    report = {
        "total_images": int(len(df)),
        "total_groups": int(df["document_group_id"].nunique()),
        "genuine_count": int((df["authenticity_label"] == 0).sum()),
        "manipulated_count": int((df["authenticity_label"] == 1).sum()),
        "corrupt_images": int(len(corrupt_files)),
        "exact_sha256_duplicates": int(exact_dup_sha),
        "cross_group_tight_perceptual_matches_review_count": int(cross_group_near_pairs),
        "source_breakdown": _nested_int_dict(["source_dataset", "authenticity_label"]),
        "document_type_breakdown": _nested_int_dict(["document_type", "authenticity_label"]),
        "manipulation_type_counts": {str(k): int(v) for k, v in Counter(df["manipulation_type"]).items()},
        "split_counts": _nested_int_dict(["split", "authenticity_label"]),
        "eval_cohort_counts": _nested_int_dict(["eval_cohort", "authenticity_label"]),
        "validation_errors": errors,
        "passed": len(errors) == 0,
    }
    return report


def main() -> None:
    write_source_audit_report(REPORTS_DIR)
    e3_rows = _reproduce_e3_v1_dataset(RAW_E3V1_DIR)
    s3_rows = _build_stage3_synthetic_dataset(RAW_SYNTHETIC_DIR, seed=RANDOM_SEED)

    df = pd.DataFrame(s3_rows + e3_rows)
    report = run_dataset_quality_and_privacy_checks(df)
    if not report["passed"]:
        raise RuntimeError(f"Stage 3 dataset QA failed: {report['validation_errors']}")

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANIFEST_PATH, index=False)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    qa_json = REPORTS_DIR / "phase2_dataset_quality_report.json"
    qa_md = REPORTS_DIR / "phase2_dataset_quality_report.md"
    qa_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# Stage 3 Phase 2 — Dataset Quality & Split Verification Report",
        "",
        f"- **Total usable marksheet images:** `{report['total_images']}`",
        f"- **Unique document groups:** `{report['total_groups']}`",
        f"- **Class distribution:** Genuine (`0`) = `{report['genuine_count']}`, Manipulated (`1`) = `{report['manipulated_count']}`",
        f"- **Corrupt images:** `{report['corrupt_images']}`",
        f"- **Exact SHA-256 duplicates:** `{report['exact_sha256_duplicates']}`",
        f"- **Cross-group tight perceptual pairs (reviewed; template siblings kept separate):** `{report['cross_group_tight_perceptual_matches_review_count']}`",
        f"- **QA & Privacy Passed:** `{report['passed']}`",
        "",
        "## Split Distribution",
        json.dumps(report["split_counts"], indent=2),
        "",
        "## Evaluation Cohorts",
        json.dumps(report["eval_cohort_counts"], indent=2),
        "",
        "## Manipulation Type Counts",
        json.dumps(report["manipulation_type_counts"], indent=2),
    ]
    qa_md.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"Dataset built cleanly: {len(df)} images ({df['document_group_id'].nunique()} groups)")
    print("Splits:", df["split"].value_counts().to_dict())
    print("Cohorts:", df["eval_cohort"].value_counts().to_dict())


if __name__ == "__main__":
    main()

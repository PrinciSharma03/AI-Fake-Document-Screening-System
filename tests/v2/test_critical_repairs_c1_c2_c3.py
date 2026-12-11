"""Regression tests for Critical Audit Findings C1, C2, and C3."""

from __future__ import annotations

import hashlib
import random
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pymupdf
from PIL import Image, PngImagePlugin

from src.data_processing.generate_marksheets import draw_marksheet, random_values
from src.v2.config import ROOT
from src.v2.dataset.deduplicate import (
    compute_dhash,
    compute_phash,
    compute_pixel_sha256,
    compute_sha256,
    detect_duplicates,
)
from src.v2.dataset.privacy import (
    audit_privacy,
    check_gitignore_protection,
    check_metadata_privacy,
    check_report_privacy,
    create_sanitized_copy,
    inspect_file_metadata_pii,
)
from src.v2.dataset.split_dataset import assign_splits, get_protocol_test_subset
from src.v2.evaluation.protocols import evaluate_protocols_separately
from src.v2.ingestion.document_loader import DocumentValidationError, ingest_document


class CriticalRepairsC1C2C3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls.temp_dir.name)

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    # ------------------------------------------------------------------
    # C1: Conservative duplicate detection
    # ------------------------------------------------------------------
    def test_c1_distinct_same_template_marksheets_not_falsely_merged(self):
        random.seed(1234)
        rows = []
        distinct_paths = []
        for idx in range(1, 6):
            img = np.array(draw_marksheet(random_values()))
            p = self.tmp / f"tmpl_distinct_{idx}.jpg"
            cv2.imwrite(str(p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
            distinct_paths.append(p)
            rows.append(
                {
                    "image_id": f"D_{idx}",
                    "document_group_id": f"G_{idx}",
                    "file_relpath": str(p),
                }
            )

        df = pd.DataFrame(rows)
        updated, confirmed, review = detect_duplicates(df, root_dir=self.tmp)

        # False positive rate across distinct students on the exact same template MUST be 0.
        self.assertEqual(len(confirmed), 0, f"Distinct marksheets falsely merged: {confirmed}")
        self.assertEqual(updated["duplicate_cluster_id"].nunique(), 5)
        # Weak perceptual matches from shared template should surface as manual review, never merged.
        self.assertGreater(len(review), 0)
        self.assertTrue((updated["duplicate_status"] == "manual_review").any())

        # Deterministic IDs regardless of DataFrame row order.
        updated_rev, confirmed_rev, _ = detect_duplicates(df.iloc[::-1].reset_index(drop=True), root_dir=self.tmp)
        map_fwd = updated.set_index("image_id")["duplicate_cluster_id"].to_dict()
        map_rev = updated_rev.set_index("image_id")["duplicate_cluster_id"].to_dict()
        self.assertEqual(map_fwd, map_rev)
        self.assertEqual(len(confirmed_rev), 0)

    def test_c1_exact_pixel_recompressed_rotated_and_cropped_behavior(self):
        random.seed(77)
        base_pil = draw_marksheet(random_values())
        base_rgb = np.array(base_pil)

        orig_jpg = self.tmp / "c1_orig.jpg"
        cv2.imwrite(str(orig_jpg), cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])

        # Byte-identical copy (same sha256)
        byte_copy = self.tmp / "c1_byte_copy.jpg"
        byte_copy.write_bytes(orig_jpg.read_bytes())

        # Pixel-identical copy in PNG vs PNG with different text metadata chunk (different bytes, same pixels)
        png_a = self.tmp / "c1_px_a.png"
        png_b = self.tmp / "c1_px_b.png"
        base_pil.save(png_a, format="PNG")
        meta = PngImagePlugin.PngInfo()
        meta.add_text("Comment", "re-encoded-lossless")
        base_pil.save(png_b, format="PNG", pnginfo=meta)
        self.assertNotEqual(compute_sha256(png_a), compute_sha256(png_b))
        self.assertEqual(compute_pixel_sha256(png_a), compute_pixel_sha256(png_b))

        # JPEG recompressed copy of orig_jpg (same decoded content, different sha256 & pixels)
        recomp_jpg = self.tmp / "c1_recomp.jpg"
        decoded_orig = Image.open(orig_jpg).convert("RGB")
        decoded_orig.save(recomp_jpg, format="JPEG", quality=62)

        # Rotated 3 deg & 5% cropped copies (uncertain / false negative without geometric deskew)
        h, w = base_rgb.shape[:2]
        rot3 = cv2.warpAffine(
            base_rgb,
            cv2.getRotationMatrix2D((w / 2, h / 2), 3.0, 1.0),
            (w, h),
            borderValue=(248, 248, 244),
        )
        rot_jpg = self.tmp / "c1_rot3.jpg"
        cv2.imwrite(str(rot_jpg), cv2.cvtColor(rot3, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])

        crop5 = base_rgb[int(h * 0.05) : int(h * 0.95), int(w * 0.05) : int(w * 0.95)]
        crop_jpg = self.tmp / "c1_crop5.jpg"
        cv2.imwrite(str(crop_jpg), cv2.cvtColor(crop5, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])

        df = pd.DataFrame(
            [
                {"image_id": "ORIG", "document_group_id": "G0", "file_relpath": str(orig_jpg)},
                {"image_id": "BYTE", "document_group_id": "G1", "file_relpath": str(byte_copy)},
                {"image_id": "RECOMP", "document_group_id": "G2", "file_relpath": str(recomp_jpg)},
                {"image_id": "PNG_A", "document_group_id": "G3", "file_relpath": str(png_a)},
                {"image_id": "PNG_B", "document_group_id": "G4", "file_relpath": str(png_b)},
                {"image_id": "ROT3", "document_group_id": "G5", "file_relpath": str(rot_jpg)},
                {"image_id": "CROP5", "document_group_id": "G6", "file_relpath": str(crop_jpg)},
            ]
        )
        updated, confirmed, _ = detect_duplicates(df, root_dir=self.tmp)
        cids = updated.set_index("image_id")["duplicate_cluster_id"].to_dict()

        # Byte-identical & JPEG-recompressed match ORIG; pixel-identical PNG_A & PNG_B match each other.
        self.assertEqual(cids["ORIG"], cids["BYTE"])
        self.assertEqual(cids["ORIG"], cids["RECOMP"])
        self.assertEqual(cids["PNG_A"], cids["PNG_B"])
        self.assertTrue(any("pixel_sha256" in r for r in confirmed["match_reasons"]))
        self.assertTrue(any("exact_sha256" in r for r in confirmed["match_reasons"]))
        self.assertTrue(any("verified_near_duplicate" in r for r in confirmed["match_reasons"]))

        # Documented conservative limitation (FN rather than FP): 3-deg rotation and 5% crop
        # fall outside unaligned perceptual matching and are NOT falsely claimed as confirmed matches.
        self.assertNotEqual(cids["ORIG"], cids["ROT3"])
        self.assertNotEqual(cids["ORIG"], cids["CROP5"])

        # Preserving existing clusters raises if partial clusters exist instead of silently discarding.
        partial = updated.copy()
        partial.loc[partial["image_id"] == "ROT3", "duplicate_cluster_id"] = ""
        with self.assertRaises(ValueError):
            detect_duplicates(partial, root_dir=self.tmp, preserve_existing_clusters=True)

    def test_c1_no_transitive_chaining_on_unverified_perceptual_matches(self):
        # 1. Craft hashes where A<->B (p_dist=4, d_dist=64) and B<->C (p_dist=60, d_dist=4)
        # would have transitively chained under old OR-logic. Now completely rejected from merging.
        df_or = pd.DataFrame(
            [
                {"image_id": "A", "document_group_id": "G1", "phash": "0000000000000000", "dhash": "0000000000000000"},
                {"image_id": "B", "document_group_id": "G2", "phash": "000000000000000f", "dhash": "ffffffffffffffff"},
                {"image_id": "C", "document_group_id": "G3", "phash": "ffffffffffffffff", "dhash": "fffffffffffffff0"},
            ]
        )
        updated_or, confirmed_or, _ = detect_duplicates(df_or, root_dir=self.tmp, recompute_missing_hashes=False)
        self.assertEqual(len(confirmed_or), 0)
        self.assertEqual(updated_or["duplicate_cluster_id"].nunique(), 3)

        # 2. Weak perceptual candidates inside the review band (e.g. A<->B p=4,d=8; B<->C p=8,d=4)
        # must surface as manual_review candidates without merging or chaining A-B-C.
        df_weak = pd.DataFrame(
            [
                {"image_id": "A", "document_group_id": "G1", "phash": "0000000000000000", "dhash": "0000000000000000"},
                {"image_id": "B", "document_group_id": "G2", "phash": "000000000000000f", "dhash": "00000000000000ff"},
                {"image_id": "C", "document_group_id": "G3", "phash": "0000000000000fff", "dhash": "00000000000000f0"},
            ]
        )
        updated, confirmed, review = detect_duplicates(df_weak, root_dir=self.tmp, recompute_missing_hashes=False)
        self.assertEqual(len(confirmed), 0)
        self.assertEqual(updated["duplicate_cluster_id"].nunique(), 3)
        self.assertGreaterEqual(len(review), 2)

    # ------------------------------------------------------------------
    # C2: Consistent external_real_world protocol rules
    # ------------------------------------------------------------------
    def _base_train_rows(self) -> list[dict[str, str]]:
        return [
            {
                "image_id": f"TR_{i}",
                "source_id": "SYN_TRAIN",
                "document_group_id": f"G_TR_{i}",
                "institution_id": "INST_TRAIN",
                "template_id": "TMPL_TRAIN",
                "source_type": "synthetic_genuine" if i % 2 == 0 else "controlled_manipulated",
                "authenticity": "genuine" if i % 2 == 0 else "manipulated",
                "manipulation_type": "none" if i % 2 == 0 else "marks_alteration",
                "document_type": "semester_marksheet",
                "image_format": "jpg",
                "resolution": "1000x1300",
                "split": "unassigned",
                "duplicate_cluster_id": f"CL_TR_{i}",
            }
            for i in range(1, 7)
        ]

    def test_c2_external_real_world_genuine_only_and_paired_twins(self):
        # 1. Genuine-only external real cohort
        rows_gen = self._base_train_rows() + [
            {
                "image_id": "REAL_G1",
                "source_id": "REAL_PARTNER_A",
                "document_group_id": "G_REAL_1",
                "institution_id": "INST_REAL_A",
                "template_id": "TMPL_REAL_A",
                "source_type": "permissioned_real",
                "authenticity": "genuine",
                "manipulation_type": "none",
                "document_type": "board_exam_marksheet",
                "image_format": "scanned_pdf",
                "resolution": "1653x2339",
                "split": "unassigned",
                "duplicate_cluster_id": "CL_REAL_1",
            }
        ]
        split_gen = assign_splits(pd.DataFrame(rows_gen), external_real_sources=["REAL_PARTNER_A"])
        ext_gen = get_protocol_test_subset(split_gen, "external_real_world")
        self.assertEqual(list(ext_gen["image_id"]), ["REAL_G1"])

        # 2. External cohort with permissioned_real original + paired controlled_manipulated twin
        rows_paired = rows_gen + [
            {
                "image_id": "REAL_G1_TWIN",
                "source_id": "REAL_PARTNER_A",
                "document_group_id": "G_REAL_1",
                "institution_id": "INST_REAL_A",
                "template_id": "TMPL_REAL_A",
                "source_type": "controlled_manipulated",
                "authenticity": "manipulated",
                "manipulation_type": "marks_alteration",
                "document_type": "board_exam_marksheet",
                "image_format": "png",
                "resolution": "1653x2339",
                "split": "unassigned",
                "duplicate_cluster_id": "CL_REAL_1_EDIT",
            }
        ]
        split_paired = assign_splits(pd.DataFrame(rows_paired), external_real_sources=["REAL_PARTNER_A"])
        ext_paired = get_protocol_test_subset(split_paired, "external_real_world")
        self.assertEqual(set(ext_paired["image_id"]), {"REAL_G1", "REAL_G1_TWIN"})
        preds = {
            str(r["image_id"]): {
                "pred_label": 1 if r["authenticity"] == "manipulated" else 0,
                "status": "Suspicious" if r["authenticity"] == "manipulated" else "Genuine-looking",
            }
            for _, r in split_paired[split_paired["split"] == "test"].iterrows()
        }
        eval_df = evaluate_protocols_separately(split_paired, preds)
        ext_row = eval_df[eval_df["protocol"] == "external_real_world"].iloc[0]
        self.assertTrue(ext_row["evaluated"])
        self.assertEqual(ext_row["n_samples"], 2)

    def test_c2_rejects_synthetic_unpaired_and_leaked_external_cohorts(self):
        # 1. Reject synthetic_genuine tagged into external_real_sources
        bad_syn = self._base_train_rows() + [
            {
                "image_id": "BAD_SYN",
                "source_id": "REAL_PARTNER_A",
                "document_group_id": "G_BAD_SYN",
                "institution_id": "INST_REAL_A",
                "template_id": "TMPL_REAL_A",
                "source_type": "synthetic_genuine",
                "authenticity": "genuine",
                "manipulation_type": "none",
                "document_type": "semester_marksheet",
                "image_format": "jpg",
                "resolution": "1000x1300",
                "split": "unassigned",
                "duplicate_cluster_id": "CL_BAD_SYN",
            }
        ]
        with self.assertRaises(ValueError):
            assign_splits(pd.DataFrame(bad_syn), external_real_sources=["REAL_PARTNER_A"])

        # 2. Reject unpaired controlled_manipulated without permissioned_real original in group
        bad_unpaired = self._base_train_rows() + [
            {
                "image_id": "BAD_UNPAIRED",
                "source_id": "REAL_PARTNER_A",
                "document_group_id": "G_UNPAIRED",
                "institution_id": "INST_REAL_A",
                "template_id": "TMPL_REAL_A",
                "source_type": "controlled_manipulated",
                "authenticity": "manipulated",
                "manipulation_type": "marks_alteration",
                "document_type": "semester_marksheet",
                "image_format": "png",
                "resolution": "1000x1300",
                "split": "unassigned",
                "duplicate_cluster_id": "CL_UNPAIRED",
            }
        ]
        with self.assertRaises(ValueError):
            assign_splits(pd.DataFrame(bad_unpaired), external_real_sources=["REAL_PARTNER_A"])

        # 3. Reject external institution overlapping with training institution
        bad_inst_overlap = self._base_train_rows() + [
            {
                "image_id": "BAD_OVERLAP",
                "source_id": "REAL_PARTNER_A",
                "document_group_id": "G_REAL_LEAK",
                "institution_id": "INST_TRAIN",  # overlaps training!
                "template_id": "TMPL_REAL_A",
                "source_type": "permissioned_real",
                "authenticity": "genuine",
                "manipulation_type": "none",
                "document_type": "semester_marksheet",
                "image_format": "scanned_pdf",
                "resolution": "1653x2339",
                "split": "unassigned",
                "duplicate_cluster_id": "CL_LEAK",
            }
        ]
        with self.assertRaises(ValueError):
            assign_splits(pd.DataFrame(bad_inst_overlap), external_real_sources=["REAL_PARTNER_A"])

        # 4. get_protocol_test_subset enforces identical rules on manually constructed DataFrames
        manual_bad = pd.DataFrame(bad_syn)
        manual_bad["split"] = "train"
        manual_bad["eval_protocol"] = "train"
        manual_bad.loc[manual_bad["image_id"] == "BAD_SYN", ["split", "eval_protocol"]] = ["test", "external_real_world"]
        with self.assertRaises(ValueError):
            get_protocol_test_subset(manual_bad, "external_real_world")

    # ------------------------------------------------------------------
    # C3: Privacy hardening and Git protection
    # ------------------------------------------------------------------
    def test_c3_requires_pii_redacted_column_and_detects_identifiable_filenames_and_notes(self):
        # Missing pii_redacted column must fail when permissioned_real rows exist
        no_col = pd.DataFrame(
            [
                {
                    "image_id": "real_0001",
                    "source_type": "permissioned_real",
                    "file_relpath": "data/v2/raw/permissioned_real/inst01/real_0001.pdf",
                }
            ]
        )
        issues_no_col = check_metadata_privacy(no_col)
        self.assertTrue(any("missing" in m and "pii_redacted" in m for m in issues_no_col))

        # Identifiable student name, roll number, and email in metadata fields must fail
        pii_paths = pd.DataFrame(
            [
                {
                    "image_id": "real_0002",
                    "source_type": "permissioned_real",
                    "pii_redacted": "true",
                    "file_relpath": "data/v2/raw/permissioned_real/Aarav_Sharma_roll_20241234.pdf",
                    "notes": "contact parent@example.com",
                }
            ]
        )
        issues_pii = check_metadata_privacy(pii_paths)
        self.assertTrue(any("not an opaque" in m for m in issues_pii))
        self.assertTrue(any("email" in m for m in issues_pii))

        # Clean opaque permissioned_real passes metadata check, while audit still emits attestation caveat
        opaque_ok = pd.DataFrame(
            [
                {
                    "image_id": "doc_8f1a2b3c4d5e",
                    "source_id": "partner_u01_b01",
                    "source_type": "permissioned_real",
                    "pii_redacted": "true",
                    "file_relpath": "data/v2/raw/permissioned_real/u01/doc_8f1a2b3c4d5e.pdf",
                    "rendered_path": "data/v2/processed/rendered_pages/doc_8f1a2b3c4d5e_p001.png",
                    "notes": "verified batch 1",
                }
            ]
        )
        self.assertEqual(check_metadata_privacy(opaque_ok), [])
        audit = audit_privacy(root_dir=ROOT, metadata_df=opaque_ok)
        self.assertTrue(audit["passed"], audit["issues"])
        self.assertIn("does NOT prove", str(audit["attestation_warning"]))

    def test_c3_inspects_and_safely_sanitizes_pdf_and_exif_metadata_without_touching_source(self):
        # 1. PDF with embedded Author/Title/XMP metadata
        raw_pdf = self.tmp / "doc_raw_meta.pdf"
        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 90), "Opaque transcript layout text line 12345", fontsize=13)
        doc.set_metadata({"author": "Aarav Sharma", "title": "student_dob_1999@example.com"})
        doc.save(raw_pdf)
        doc.close()
        orig_pdf_sha = hashlib.sha256(raw_pdf.read_bytes()).hexdigest()

        pdf_flags = inspect_file_metadata_pii(raw_pdf)
        self.assertTrue(any("author" in f for f in pdf_flags))
        with self.assertRaises(DocumentValidationError):
            ingest_document(raw_pdf, save_rendered_pages=False, reject_pii_metadata=True)

        sanitized_pdf = self.tmp / "doc_clean_meta.pdf"
        create_sanitized_copy(raw_pdf, sanitized_pdf)
        self.assertEqual(hashlib.sha256(raw_pdf.read_bytes()).hexdigest(), orig_pdf_sha)
        self.assertEqual(inspect_file_metadata_pii(sanitized_pdf), [])

        # 2. Image with EXIF Artist & GPS tags
        raw_img = self.tmp / "img_with_exif.jpg"
        arr = np.full((320, 320, 3), 240, dtype=np.uint8)
        pil_img = Image.fromarray(arr)
        exif = pil_img.getexif()
        exif[0x013B] = "Rahul Verma"  # Artist
        exif[0x010E] = "phone_capture_9876543210"  # ImageDescription
        pil_img.save(raw_img, format="JPEG", exif=exif)
        orig_img_sha = hashlib.sha256(raw_img.read_bytes()).hexdigest()

        img_flags = inspect_file_metadata_pii(raw_img)
        self.assertTrue(any("Artist" in f for f in img_flags))
        with self.assertRaises(DocumentValidationError):
            ingest_document(raw_img, reject_pii_metadata=True)

        sanitized_img = self.tmp / "img_clean.jpg"
        create_sanitized_copy(raw_img, sanitized_img)
        self.assertEqual(hashlib.sha256(raw_img.read_bytes()).hexdigest(), orig_img_sha)
        self.assertEqual(inspect_file_metadata_pii(sanitized_img), [])

    def test_c3_report_privacy_and_gitignore_ordering(self):
        self.assertEqual(check_gitignore_protection(ROOT / ".gitignore"), [])

        # Verify broken .gitignore ordering (like trailing *permissioned_real*) is caught
        bad_gitignore = self.tmp / "bad.gitignore"
        bad_gitignore.write_text(
            "data/v2/*\n"
            "data/v2/raw/permissioned_real/*\n"
            "!data/v2/raw/permissioned_real/.gitkeep\n"
            "data/v2/manifests/*\n"
            "reports/v2/*\n"
            "!reports/v2/.gitkeep\n"
            "models/v2/*\n"
            "uploads/*\n"
            "*.pdf\n"
            "*permissioned_real*\n",
            encoding="utf-8",
        )
        gi_issues = check_gitignore_protection(bad_gitignore)
        self.assertTrue(any("ordering conflict" in m for m in gi_issues))

        # Verify report scanner flags user home directory leaks
        leaky_report = self.tmp / "leaky_report.md"
        leaky_report.write_text(
            r"- Missing file: C:\Users\Someone\private\student_marksheet.pdf",
            encoding="utf-8",
        )
        rep_issues = check_report_privacy(leaky_report)
        self.assertGreater(len(rep_issues), 0)


if __name__ == "__main__":
    unittest.main()

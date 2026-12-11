import hashlib
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pymupdf
from PIL import Image, ImageDraw

from src.v2.config import (
    ALL_METADATA_COLUMNS,
    E3_V1_BACKUP_PATH,
    E3_V1_MODEL_PATH,
    EVALUATION_PROTOCOLS,
    ROOT,
)
from src.v2.dataset.dataset_report import build_dataset_quality_report, write_dataset_quality_reports
from src.v2.dataset.deduplicate import assign_duplicate_clusters, compute_dhash, compute_phash, hamming_distance
from src.v2.dataset.ingest_manifest import register_documents_to_manifest
from src.v2.dataset.privacy import audit_privacy, check_gitignore_protection, check_metadata_privacy
from src.v2.dataset.schema import validate_metadata_dataframe
from src.v2.dataset.split_dataset import assign_splits, get_protocol_test_subset, verify_split_isolation
from src.v2.evaluation.protocols import compute_binary_screening_metrics, evaluate_protocols_separately
from src.v2.ingestion.document_loader import (
    CorruptedDocumentError,
    EncryptedDocumentError,
    FileSizeLimitError,
    PageLimitError,
    UnsupportedFormatError,
    ingest_document,
)


def _draw_test_page(seed: int, size: tuple[int, int] = (400, 520)) -> np.ndarray:
    """Create a deterministic non-uniform test raster image inside temporary test storage."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", size, (245, 245, 242))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, size[0], 60], fill=(35, 70, 130))
    for i in range(6):
        y = 95 + i * 58
        x1 = int(rng.integers(140, 360))
        draw.rectangle([30, y, x1, y + 20], fill=(40 + i * 10, 40, 50))
        draw.line([25, y + 32, size[0] - 25, y + 32], fill=(190, 190, 190), width=1)
    arr = np.array(img, dtype=np.uint8)
    noise = rng.integers(-4, 5, size=arr.shape, dtype=np.int16)
    return np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _make_digital_pdf(path: Path, pages_text: list[str]) -> None:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 90), text, fontsize=14, fontname="helv")
        page.draw_rect(pymupdf.Rect(60, 60, 535, 160), color=(0.15, 0.25, 0.55), width=1.5)
    doc.save(path)
    doc.close()


def _make_scanned_pdf(path: Path, rgb_pages: list[np.ndarray]) -> None:
    doc = pymupdf.open()
    for idx, rgb in enumerate(rgb_pages):
        page = doc.new_page(width=595, height=842)
        img_path = path.with_name(f"{path.stem}_embed_{idx}.png")
        Image.fromarray(rgb).save(img_path, format="PNG")
        page.insert_image(pymupdf.Rect(20, 20, 575, 822), filename=str(img_path))
        img_path.unlink()
    doc.save(path)
    doc.close()


class V2InfrastructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls.temp_dir.name)
        cls.render_dir = cls.tmp / "rendered"

        # Valid JPG, JPEG, PNG
        cls.page1 = _draw_test_page(seed=101)
        cls.page2 = _draw_test_page(seed=202)
        cls.jpg_path = cls.tmp / "doc_a.jpg"
        cls.jpeg_path = cls.tmp / "doc_b.jpeg"
        cls.png_path = cls.tmp / "doc_c.png"
        Image.fromarray(cls.page1).save(cls.jpg_path, format="JPEG", quality=92)
        # Recompressed copy -> exact visual near-duplicate of page1
        Image.fromarray(cls.page1).save(cls.jpeg_path, format="JPEG", quality=68)
        Image.fromarray(cls.page2).save(cls.png_path, format="PNG")

        # Digital PDF (single-page) and Multi-page Digital PDF
        cls.digital_pdf = cls.tmp / "digital_single.pdf"
        _make_digital_pdf(
            cls.digital_pdf,
            ["Northfield University Statement of Marks\nMathematics 84 Physics 79 Total 163"],
        )
        cls.multipage_pdf = cls.tmp / "digital_multi.pdf"
        _make_digital_pdf(
            cls.multipage_pdf,
            [
                "Semester I Transcript - Roll No 2025001 - Mathematics 88",
                "Semester II Transcript - Roll No 2025001 - Algorithms 91",
            ],
        )

        # Scanned PDF (embedded raster, no text layer)
        cls.scanned_pdf = cls.tmp / "scanned_doc.pdf"
        _make_scanned_pdf(cls.scanned_pdf, [cls.page2])

        # Encrypted PDF
        cls.encrypted_pdf = cls.tmp / "encrypted.pdf"
        plain_doc = pymupdf.open()
        p = plain_doc.new_page()
        p.insert_text((72, 72), "Protected transcript content here", fontsize=12)
        plain_doc.save(
            cls.encrypted_pdf,
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw="secret123",
            owner_pw="owner123",
        )
        plain_doc.close()

        # Corrupt / malformed files
        cls.empty_file = cls.tmp / "empty.pdf"
        cls.empty_file.write_bytes(b"")

        cls.corrupt_png = cls.tmp / "corrupt.png"
        cls.corrupt_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"corrupted-payload")

        cls.corrupt_pdf = cls.tmp / "corrupt.pdf"
        cls.corrupt_pdf.write_bytes(b"%PDF-1.7\n%broken-xref-and-body")

        cls.spoofed_jpg = cls.tmp / "spoofed.jpg"
        cls.spoofed_jpg.write_bytes(b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n")

        cls.tiny_png = cls.tmp / "tiny.png"
        Image.new("RGB", (64, 64), (240, 240, 240)).save(cls.tiny_png, format="PNG")

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def test_e3_v1_model_backup_and_artifact_intact(self):
        self.assertTrue(E3_V1_MODEL_PATH.is_file())
        self.assertTrue(E3_V1_BACKUP_PATH.is_file())
        orig_sha = hashlib.sha256(E3_V1_MODEL_PATH.read_bytes()).hexdigest()
        bak_sha = hashlib.sha256(E3_V1_BACKUP_PATH.read_bytes()).hexdigest()
        self.assertEqual(orig_sha, bak_sha)

    def test_image_and_pdf_ingestion_preserves_originals(self):
        jpg_res = ingest_document(self.jpg_path)
        self.assertEqual(jpg_res.image_format, "jpg")
        self.assertEqual(jpg_res.page_count, 1)
        self.assertEqual(jpg_res.pages[0].resolution, "400x520")
        self.assertIsNone(jpg_res.pages[0].rendered_path)

        png_res = ingest_document(self.png_path)
        self.assertEqual(png_res.image_format, "png")

        before_dig_sha = hashlib.sha256(self.digital_pdf.read_bytes()).hexdigest()
        dig_res = ingest_document(self.digital_pdf, render_output_dir=self.render_dir / "dig")
        after_dig_sha = hashlib.sha256(self.digital_pdf.read_bytes()).hexdigest()
        self.assertEqual(before_dig_sha, after_dig_sha)
        self.assertEqual(dig_res.image_format, "digital_pdf")
        self.assertEqual(dig_res.pdf_kind, "digital_text")
        self.assertTrue(dig_res.pages[0].has_text_layer)
        self.assertTrue(Path(dig_res.pages[0].rendered_path).is_file())

        scan_res = ingest_document(self.scanned_pdf, render_output_dir=self.render_dir / "scan")
        self.assertEqual(scan_res.image_format, "scanned_pdf")
        self.assertEqual(scan_res.pdf_kind, "scanned_raster")
        self.assertFalse(scan_res.pages[0].has_text_layer)
        self.assertEqual(scan_res.pages[0].embedded_image_count, 1)
        self.assertTrue(Path(scan_res.pages[0].rendered_path).is_file())

        multi_res = ingest_document(self.multipage_pdf, render_output_dir=self.render_dir / "multi")
        self.assertEqual(multi_res.page_count, 2)
        self.assertEqual(len(multi_res.pages), 2)
        for page in multi_res.pages:
            self.assertTrue(Path(page.rendered_path).is_file())

    def test_rejects_corrupt_encrypted_spoofed_and_oversized_inputs(self):
        with self.assertRaises(FileSizeLimitError):
            ingest_document(self.empty_file)
        with self.assertRaises(CorruptedDocumentError):
            ingest_document(self.corrupt_png)
        with self.assertRaises(CorruptedDocumentError):
            ingest_document(self.corrupt_pdf)
        with self.assertRaises(EncryptedDocumentError):
            ingest_document(self.encrypted_pdf)
        with self.assertRaises(UnsupportedFormatError):
            ingest_document(self.spoofed_jpg)
        with self.assertRaises(CorruptedDocumentError):
            ingest_document(self.tiny_png)
        with self.assertRaises(PageLimitError):
            ingest_document(self.multipage_pdf, max_pages=1, save_rendered_pages=False)

    def test_exact_and_near_duplicate_clustering(self):
        exact_copy = self.tmp / "doc_a_copy.jpg"
        exact_copy.write_bytes(self.jpg_path.read_bytes())

        d_exact = hamming_distance(compute_dhash(self.jpg_path), compute_dhash(exact_copy))
        self.assertEqual(d_exact, 0)
        p_near = hamming_distance(compute_phash(self.jpg_path), compute_phash(self.jpeg_path))
        self.assertLessEqual(p_near, 4)

        records = [
            {
                "image_id": "IMG_1",
                "source_id": "SYN_SRC",
                "document_group_id": "GRP_1",
                "institution_id": "INST_1",
                "template_id": "TMPL_1",
                "source_type": "synthetic_genuine",
                "authenticity": "genuine",
                "manipulation_type": "none",
                "document_type": "semester_marksheet",
                "file_path": str(self.jpg_path),
                "benign_transforms": "none",
            },
            {
                "image_id": "IMG_1_EXACT",
                "source_id": "SYN_SRC",
                "document_group_id": "GRP_99",
                "institution_id": "INST_1",
                "template_id": "TMPL_1",
                "source_type": "synthetic_genuine",
                "authenticity": "genuine",
                "manipulation_type": "none",
                "document_type": "semester_marksheet",
                "file_path": str(exact_copy),
                "benign_transforms": "none",
            },
            {
                "image_id": "IMG_1_RECOMP",
                "source_id": "SYN_SRC",
                "document_group_id": "GRP_1",
                "institution_id": "INST_1",
                "template_id": "TMPL_1",
                "source_type": "synthetic_genuine",
                "authenticity": "genuine",
                "manipulation_type": "none",
                "document_type": "semester_marksheet",
                "file_path": str(self.jpeg_path),
                "benign_transforms": "jpeg_recompress",
            },
            {
                "image_id": "IMG_2_DISTINCT",
                "source_id": "SYN_SRC",
                "document_group_id": "GRP_2",
                "institution_id": "INST_1",
                "template_id": "TMPL_1",
                "source_type": "synthetic_genuine",
                "authenticity": "genuine",
                "manipulation_type": "none",
                "document_type": "semester_marksheet",
                "file_path": str(self.png_path),
                "benign_transforms": "none",
            },
        ]
        manifest = register_documents_to_manifest(records, root_dir=self.tmp, render_output_dir=self.render_dir)
        clusters = manifest.set_index("image_id")["duplicate_cluster_id"].to_dict()
        self.assertEqual(clusters["IMG_1"], clusters["IMG_1_EXACT"])
        self.assertEqual(clusters["IMG_1"], clusters["IMG_1_RECOMP"])
        self.assertNotEqual(clusters["IMG_1"], clusters["IMG_2_DISTINCT"])

    def test_schema_validation_rejects_invalid_labels_and_allows_benign_transforms(self):
        base_row = {
            "image_id": "DOC_1",
            "source_id": "SRC_1",
            "document_group_id": "GRP_1",
            "institution_id": "INST_1",
            "template_id": "TMPL_1",
            "source_type": "synthetic_genuine",
            "authenticity": "genuine",
            "manipulation_type": "none",
            "document_type": "board_exam_marksheet",
            "image_format": "jpg",
            "resolution": "400x520",
            "split": "train",
            "file_relpath": str(self.jpg_path),
            "benign_transforms": "rotation|jpeg_recompress|gaussian_blur|brightness_contrast",
        }
        ok_df = pd.DataFrame([base_row])
        ok_report = validate_metadata_dataframe(ok_df, root_dir=self.tmp, check_files=True)
        self.assertTrue(ok_report.valid, ok_report.errors)

        # Genuine with manipulation_type != none must fail
        bad1 = base_row.copy()
        bad1["manipulation_type"] = "marks_alteration"
        rep1 = validate_metadata_dataframe(pd.DataFrame([bad1]), root_dir=self.tmp, check_files=False)
        self.assertFalse(rep1.valid)

        # Manipulated with manipulation_type == none must fail
        bad2 = base_row.copy()
        bad2["source_type"] = "controlled_manipulated"
        bad2["authenticity"] = "manipulated"
        bad2["manipulation_type"] = "none"
        rep2 = validate_metadata_dataframe(pd.DataFrame([bad2]), root_dir=self.tmp, check_files=False)
        self.assertFalse(rep2.valid)

        # Unknown benign transform must fail
        bad3 = base_row.copy()
        bad3["benign_transforms"] = "magic_filter"
        rep3 = validate_metadata_dataframe(pd.DataFrame([bad3]), root_dir=self.tmp, check_files=False)
        self.assertFalse(rep3.valid)

    def test_group_and_institution_template_leakage_protection_and_protocols(self):
        rows = []
        # 12 familiar institution groups (train/val/familiar test), 2 unseen_template groups,
        # 2 unseen_institution groups, and 2 external_real_world groups.
        for idx in range(1, 13):
            grp = f"FAM_{idx:02d}"
            rows.append({
                "image_id": f"{grp}_G",
                "source_id": "SYN_BATCH",
                "document_group_id": grp,
                "institution_id": "INST_FAM",
                "template_id": "TMPL_FAM",
                "source_type": "synthetic_genuine",
                "authenticity": "genuine",
                "manipulation_type": "none",
                "document_type": "semester_marksheet",
                "image_format": "jpg",
                "resolution": "400x520",
                "split": "unassigned",
                "duplicate_cluster_id": f"CL_{idx:02d}",
                "benign_transforms": "rotation",
                "pii_redacted": "true",
            })
            rows.append({
                "image_id": f"{grp}_M",
                "source_id": "MANIP_BATCH",
                "document_group_id": grp,
                "institution_id": "INST_FAM",
                "template_id": "TMPL_FAM",
                "source_type": "controlled_manipulated",
                "authenticity": "manipulated",
                "manipulation_type": "marks_alteration" if idx % 2 else "grade_alteration",
                "document_type": "semester_marksheet",
                "image_format": "jpg",
                "resolution": "400x520",
                "split": "unassigned",
                "duplicate_cluster_id": f"CL_{idx:02d}_M",
                "benign_transforms": "none",
                "pii_redacted": "true",
            })

        # Unseen template on familiar institution
        rows.append({
            "image_id": "UT_01_G",
            "source_id": "SYN_BATCH",
            "document_group_id": "GRP_UT_01",
            "institution_id": "INST_FAM",
            "template_id": "TMPL_UNSEEN",
            "source_type": "synthetic_genuine",
            "authenticity": "genuine",
            "manipulation_type": "none",
            "document_type": "consolidated_transcript",
            "image_format": "digital_pdf",
            "resolution": "1653x2339",
            "split": "unassigned",
            "duplicate_cluster_id": "CL_UT_01",
            "benign_transforms": "none",
            "pii_redacted": "true",
        })
        rows.append({
            "image_id": "UT_01_M",
            "source_id": "MANIP_BATCH",
            "document_group_id": "GRP_UT_01",
            "institution_id": "INST_FAM",
            "template_id": "TMPL_UNSEEN",
            "source_type": "controlled_manipulated",
            "authenticity": "manipulated",
            "manipulation_type": "font_inconsistency",
            "document_type": "consolidated_transcript",
            "image_format": "digital_pdf",
            "resolution": "1653x2339",
            "split": "unassigned",
            "duplicate_cluster_id": "CL_UT_01_M",
            "benign_transforms": "none",
            "pii_redacted": "true",
        })

        # Entirely unseen institution (2 independent groups so leakage check can test partial split leak)
        rows.append({
            "image_id": "UI_01_G",
            "source_id": "SYN_BATCH",
            "document_group_id": "GRP_UI_01",
            "institution_id": "INST_UNSEEN",
            "template_id": "TMPL_OTHER",
            "source_type": "synthetic_genuine",
            "authenticity": "genuine",
            "manipulation_type": "none",
            "document_type": "college_exam_result",
            "image_format": "scanned_pdf",
            "resolution": "1653x2339",
            "split": "unassigned",
            "duplicate_cluster_id": "CL_UI_01",
            "benign_transforms": "print_scan",
            "pii_redacted": "true",
        })
        rows.append({
            "image_id": "UI_02_G",
            "source_id": "SYN_BATCH",
            "document_group_id": "GRP_UI_02",
            "institution_id": "INST_UNSEEN",
            "template_id": "TMPL_OTHER",
            "source_type": "synthetic_genuine",
            "authenticity": "genuine",
            "manipulation_type": "none",
            "document_type": "college_exam_result",
            "image_format": "scanned_pdf",
            "resolution": "1653x2339",
            "split": "unassigned",
            "duplicate_cluster_id": "CL_UI_02",
            "benign_transforms": "print_scan",
            "pii_redacted": "true",
        })

        # External real-world cohort (contract fixture without fake real files on disk)
        rows.append({
            "image_id": "EXT_01_G",
            "source_id": "REAL_PARTNER_EXT",
            "document_group_id": "GRP_EXT_01",
            "institution_id": "INST_EXT_REAL",
            "template_id": "TMPL_EXT_REAL",
            "source_type": "permissioned_real",
            "authenticity": "genuine",
            "manipulation_type": "none",
            "document_type": "board_exam_marksheet",
            "image_format": "scanned_pdf",
            "resolution": "1653x2339",
            "split": "unassigned",
            "duplicate_cluster_id": "CL_EXT_01",
            "benign_transforms": "none",
            "pii_redacted": "true",
        })

        df = pd.DataFrame(rows)
        split_df = assign_splits(
            df,
            unseen_institutions=["INST_UNSEEN"],
            unseen_templates=["TMPL_UNSEEN"],
            external_real_sources=["REAL_PARTNER_EXT"],
            val_ratio=0.2,
            test_ratio=0.2,
            seed=42,
        )

        # Verify isolation & schema
        self.assertEqual(verify_split_isolation(split_df)["errors"], [])
        schema_rep = validate_metadata_dataframe(
            split_df,
            root_dir=self.tmp,
            check_files=False,
            unseen_institutions=["INST_UNSEEN"],
            unseen_templates=["TMPL_UNSEEN"],
        )
        self.assertTrue(schema_rep.valid, schema_rep.errors)

        # Verify each of the 4 protocols cleanly separates cohorts
        for protocol in EVALUATION_PROTOCOLS:
            sub = get_protocol_test_subset(split_df, protocol)
            self.assertGreater(len(sub), 0, f"Expected test rows for protocol {protocol}")

        # Verify intentional institution leakage is caught immediately
        leaked_inst = split_df.copy()
        leaked_inst.loc[leaked_inst["image_id"] == "UI_01_G", "split"] = "train"
        with self.assertRaises(ValueError):
            get_protocol_test_subset(leaked_inst, "unseen_institution")
        self.assertFalse(
            validate_metadata_dataframe(
                leaked_inst, root_dir=self.tmp, check_files=False, unseen_institutions=["INST_UNSEEN"]
            ).valid
        )

        # Verify intentional group & template leakage is caught immediately
        leaked_grp = split_df.copy()
        leaked_grp.loc[leaked_grp["image_id"] == "UT_01_G", "split"] = "train"
        with self.assertRaises(ValueError):
            get_protocol_test_subset(leaked_grp, "unseen_template")

        # Verify disaggregated protocol evaluation outputs 4 distinct rows (no single merged figure)
        dummy_preds = {
            str(r["image_id"]): {
                "pred_label": 1 if r["authenticity"] == "manipulated" else 0,
                "status": "Suspicious" if r["authenticity"] == "manipulated" else "Genuine-looking",
            }
            for _, r in split_df[split_df["split"] == "test"].iterrows()
        }
        eval_table = evaluate_protocols_separately(split_df, dummy_preds)
        self.assertEqual(list(eval_table["protocol"]), list(EVALUATION_PROTOCOLS))
        self.assertEqual(len(eval_table), 4)

        # Verify report generation works cleanly in temp dir
        quality = build_dataset_quality_report(split_df, root_dir=self.tmp, check_files=False)
        self.assertEqual(quality["total_rows"], len(split_df))
        json_p, md_p = write_dataset_quality_reports(
            split_df,
            root_dir=self.tmp,
            output_dir=self.tmp / "reports_out",
            check_files=False,
        )
        self.assertTrue(json_p.is_file())
        self.assertTrue(md_p.is_file())

    def test_privacy_and_gitignore_protections(self):
        self.assertEqual(check_gitignore_protection(ROOT / ".gitignore"), [])
        bad_df = pd.DataFrame([{"image_id": "X1", "student_name": "Redacted Fail"}])
        pii_issues = check_metadata_privacy(bad_df)
        self.assertTrue(any("student_name" in msg for msg in pii_issues))

        unredacted_real = pd.DataFrame(
            [{"image_id": "R1", "source_type": "permissioned_real", "pii_redacted": "false"}]
        )
        real_issues = check_metadata_privacy(unredacted_real)
        self.assertTrue(any("pii_redacted=true" in msg for msg in real_issues))

        res = audit_privacy(root_dir=ROOT)
        self.assertTrue(res["passed"], res["issues"])

    def test_metrics_calculator_rates(self):
        # Inconclusive predictions are excluded from binary confusion counts & FPR,
        # and reported separately via coverage and inconclusive_rate.
        metrics = compute_binary_screening_metrics(
            y_true=[0, 0, 1, 1],
            y_pred=[0, 1, 1, 0],
            statuses=["Genuine-looking", "Inconclusive", "Suspicious", "Genuine-looking"],
        )
        self.assertEqual(metrics["n_total_documents"], 4)
        self.assertEqual(metrics["n_binary_evaluated"], 3)
        self.assertEqual(metrics["n_inconclusive"], 1)
        self.assertAlmostEqual(metrics["coverage_rate"], 0.75)
        self.assertAlmostEqual(metrics["false_positive_rate"], 0.0)
        self.assertAlmostEqual(metrics["inconclusive_rate"], 0.25)
        self.assertEqual((metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]), (1, 0, 1, 1))


if __name__ == "__main__":
    unittest.main()

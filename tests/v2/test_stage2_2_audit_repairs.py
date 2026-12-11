"""Regression tests for Stage 2.2 Final Adversarial Audit Repairs (H1, H2, H3)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pymupdf
from PIL import Image

from src.v2.dataset.ingest_manifest import register_documents_to_manifest
from src.v2.dataset.schema import validate_metadata_dataframe
from src.v2.dataset.split_dataset import assign_splits
from src.v2.evaluation.protocols import (
    aggregate_document_predictions,
    compute_binary_screening_metrics,
    evaluate_single_protocol,
    evaluate_slice_breakdown,
)


def _make_pdf(path: Path, n_pages: int = 1, label: str = "Doc") -> None:
    doc = pymupdf.open()
    for idx in range(1, n_pages + 1):
        page = doc.new_page(width=595, height=842)
        page.insert_text(
            (48, 72),
            f"{label} Page {idx} Statement of Marks Subject Total Pass",
            fontsize=12,
        )
    doc.save(path)
    doc.close()


class Stage22AuditRepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.base = Path(cls.temp_dir.name)
        cls.root = cls.base / "repo_root"
        cls.outside = cls.base / "outside_dir"
        (cls.root / "nested" / "sub").mkdir(parents=True)
        cls.outside.mkdir(parents=True)

        cls.nested_img = cls.root / "nested" / "sub" / "doc_ok.png"
        Image.new("RGB", (320, 420), (242, 244, 246)).save(cls.nested_img, format="PNG")

        cls.nested_pdf = cls.root / "nested" / "sub" / "doc_ok.pdf"
        _make_pdf(cls.nested_pdf, n_pages=1, label="NestedOK")

        cls.nested_rendered = cls.root / "nested" / "sub" / "doc_ok_p001.png"
        Image.new("RGB", (320, 420), (235, 238, 242)).save(cls.nested_rendered, format="PNG")

        cls.outside_img = cls.outside / "outside.jpg"
        Image.new("RGB", (320, 420), (220, 225, 230)).save(cls.outside_img, format="JPEG")

        cls.outside_png = cls.outside / "outside_render.png"
        Image.new("RGB", (320, 420), (220, 225, 230)).save(cls.outside_png, format="PNG")

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def _schema_row(self, **overrides) -> dict[str, object]:
        row: dict[str, object] = {
            "image_id": "IMG_001",
            "source_id": "SRC_1",
            "document_group_id": "GRP_1",
            "institution_id": "INST_1",
            "template_id": "TMPL_1",
            "source_type": "synthetic_genuine",
            "authenticity": "genuine",
            "manipulation_type": "none",
            "document_type": "semester_marksheet",
            "image_format": "png",
            "resolution": "320x420",
            "split": "train",
            "eval_protocol": "train",
            "file_relpath": "nested/sub/doc_ok.png",
            "rendered_path": "",
            "pdf_kind": "none",
            "page_count": 1,
            "page_index": 1,
            "dpi": 200,
        }
        row.update(overrides)
        return row

    # ------------------------------------------------------------------
    # 1. H2 — Path containment and traversal protection
    # ------------------------------------------------------------------
    def test_h2_path_containment_rejects_traversal_external_drive_and_symlink_escapes(self):
        # Safe nested relative path passes both check_files=True and check_files=False
        for rel in ("nested/sub/doc_ok.png", "nested\\sub\\doc_ok.png"):
            for check_files in (True, False):
                with self.subTest(safe_rel=rel, check_files=check_files):
                    rep = validate_metadata_dataframe(
                        pd.DataFrame([self._schema_row(file_relpath=rel)]),
                        root_dir=self.root,
                        check_files=check_files,
                    )
                    self.assertTrue(rep.valid, rep.errors)

        # Traversal, external absolute, and Windows drive-letter paths fail for both check_files modes
        unsafe_source_paths = [
            "../outside_dir/outside.jpg",
            "..\\outside_dir\\outside.jpg",
            "nested/../../outside_dir/outside.jpg",
            str(self.outside_img),
            "D:\\outside\\escape.jpg",
            "Z:/outside/escape.jpg",
            "C:drive_relative_escape.jpg",
            "/etc/passwd.jpg",
            "\\\\server\\share\\escape.jpg",
        ]
        for unsafe_path in unsafe_source_paths:
            fmt = "jpg" if unsafe_path.lower().endswith(".jpg") else "png"
            for check_files in (True, False):
                with self.subTest(field="file_relpath", unsafe=unsafe_path, check_files=check_files):
                    df = pd.DataFrame([self._schema_row(image_format=fmt, file_relpath=unsafe_path)])
                    rep = validate_metadata_dataframe(df, root_dir=self.root, check_files=check_files)
                    self.assertFalse(rep.valid, f"Expected unsafe path {unsafe_path!r} to fail")

        # Equivalent containment protection on rendered_path for PDFs
        unsafe_rendered_paths = [
            "../outside_dir/outside_render.png",
            "..\\outside_dir\\outside_render.png",
            str(self.outside_png),
            "D:\\outside\\outside_render.png",
            "C:rel_render.png",
        ]
        for unsafe_ren in unsafe_rendered_paths:
            for check_files in (True, False):
                with self.subTest(field="rendered_path", unsafe=unsafe_ren, check_files=check_files):
                    df = pd.DataFrame(
                        [
                            self._schema_row(
                                image_format="digital_pdf",
                                pdf_kind="digital_text",
                                file_relpath="nested/sub/doc_ok.pdf",
                                rendered_path=unsafe_ren,
                            )
                        ]
                    )
                    rep = validate_metadata_dataframe(df, root_dir=self.root, check_files=check_files)
                    self.assertFalse(rep.valid, f"Expected unsafe rendered_path {unsafe_ren!r} to fail")

        # Symlink escaping root must fail even when filename inside root looks relative
        link_path = self.root / "nested" / "escape_link.jpg"
        symlink_created = False
        try:
            os.symlink(self.outside_img, link_path)
            symlink_created = True
        except OSError:
            symlink_created = False

        try:
            if symlink_created:
                for check_files in (True, False):
                    df_sym = pd.DataFrame(
                        [self._schema_row(image_format="jpg", file_relpath="nested/escape_link.jpg")]
                    )
                    rep_sym = validate_metadata_dataframe(df_sym, root_dir=self.root, check_files=check_files)
                    self.assertFalse(rep_sym.valid, "Symlink pointing outside root must be rejected")
            else:
                orig_resolve = Path.resolve

                def fake_resolve(path_obj: Path, strict: bool = False) -> Path:
                    if path_obj.name == "escape_link.jpg":
                        return self.outside_img
                    return orig_resolve(path_obj, strict=strict)

                with patch.object(Path, "resolve", new=fake_resolve):
                    for check_files in (True, False):
                        df_sym = pd.DataFrame(
                            [self._schema_row(image_format="jpg", file_relpath="nested/escape_link.jpg")]
                        )
                        rep_sym = validate_metadata_dataframe(df_sym, root_dir=self.root, check_files=check_files)
                        self.assertFalse(rep_sym.valid, "Resolved symlink target outside root must be rejected")
        finally:
            if link_path.exists() or link_path.is_symlink():
                link_path.unlink()

        # Internal staging inside register_documents_to_manifest continues working with root containment
        reg_render = self.root / "rendered_out"
        manifest_df = register_documents_to_manifest(
            [
                {
                    "image_id": "REG_NESTED_PDF",
                    "source_id": "SRC_1",
                    "document_group_id": "GRP_REG",
                    "institution_id": "INST_1",
                    "template_id": "TMPL_1",
                    "source_type": "synthetic_genuine",
                    "authenticity": "genuine",
                    "manipulation_type": "none",
                    "document_type": "semester_marksheet",
                    "file_path": str(self.nested_pdf),
                }
            ],
            root_dir=self.root,
            render_output_dir=reg_render,
        )
        self.assertEqual(len(manifest_df), 1)

    # ------------------------------------------------------------------
    # 2. H2 — Mandatory columns for test rows and PDFs
    # ------------------------------------------------------------------
    def test_h2_mandatory_columns_for_test_eval_protocol_and_pdf_rendered_path(self):
        # 1. Omitted eval_protocol column on split='test' must fail (both check_files=True/False)
        df_no_proto = pd.DataFrame([self._schema_row(split="test")]).drop(columns=["eval_protocol"])
        for check_files in (True, False):
            rep = validate_metadata_dataframe(df_no_proto, root_dir=self.root, check_files=check_files)
            self.assertFalse(rep.valid)
            self.assertTrue(any("eval_protocol" in e for e in rep.errors), rep.errors)

        # 2. Blank string / NaN eval_protocol on split='test' must fail
        for bad_proto in ("", "   ", np.nan):
            df_bad_proto = pd.DataFrame([self._schema_row(split="test", eval_protocol=bad_proto)])
            rep = validate_metadata_dataframe(df_bad_proto, root_dir=self.root, check_files=False)
            self.assertFalse(rep.valid)

        # 3. Omitted rendered_path column for digital_pdf or scanned_pdf when check_files=True must fail
        for pdf_fmt, pdf_kind in (("digital_pdf", "digital_text"), ("scanned_pdf", "scanned_raster")):
            df_no_ren = pd.DataFrame(
                [
                    self._schema_row(
                        image_format=pdf_fmt,
                        pdf_kind=pdf_kind,
                        file_relpath="nested/sub/doc_ok.pdf",
                    )
                ]
            ).drop(columns=["rendered_path"])
            rep = validate_metadata_dataframe(df_no_ren, root_dir=self.root, check_files=True)
            self.assertFalse(rep.valid)
            self.assertTrue(any("rendered_path" in e for e in rep.errors), rep.errors)

            # Blank, NaN, or nonexistent rendered_path when check_files=True must fail
            for bad_ren in ("", np.nan, "nested/sub/missing_page_p001.png"):
                df_bad_ren = pd.DataFrame(
                    [
                        self._schema_row(
                            image_format=pdf_fmt,
                            pdf_kind=pdf_kind,
                            file_relpath="nested/sub/doc_ok.pdf",
                            rendered_path=bad_ren,
                        )
                    ]
                )
                rep_bad = validate_metadata_dataframe(df_bad_ren, root_dir=self.root, check_files=True)
                self.assertFalse(rep_bad.valid, f"Expected failure for {pdf_fmt} rendered_path={bad_ren!r}")

        # 4. Valid PDF with existing rendered_path passes cleanly
        df_ok_pdf = pd.DataFrame(
            [
                self._schema_row(
                    image_format="digital_pdf",
                    pdf_kind="digital_text",
                    file_relpath="nested/sub/doc_ok.pdf",
                    rendered_path="nested/sub/doc_ok_p001.png",
                )
            ]
        )
        rep_ok = validate_metadata_dataframe(df_ok_pdf, root_dir=self.root, check_files=True)
        self.assertTrue(rep_ok.valid, rep_ok.errors)

    # ------------------------------------------------------------------
    # 3. H3 — Strict prediction status and authenticity validation
    # ------------------------------------------------------------------
    def test_h3_strict_status_consistency_and_authenticity_validation(self):
        # 1. Misspelled / unknown / blank / contradictory statuses rejected in metrics calculator
        for bad_st, lbl in [
            ("Inconclsuive", 0),
            ("suspicious", 1),
            ("Genuine looking", 0),
            ("Unknown", 0),
            ("", 0),
            (None, 0),
            ("Genuine-looking", 1),
            ("Suspicious", 0),
        ]:
            with self.subTest(status=bad_st, y_pred=lbl):
                with self.assertRaises(ValueError):
                    compute_binary_screening_metrics([0], [lbl], statuses=[bad_st])

        # Valid Inconclusive remains excluded from binary counts even with placeholder or None label
        inc_metrics = compute_binary_screening_metrics(
            [0, 1, 0],
            [0, 1, None],
            statuses=["Genuine-looking", "Suspicious", "Inconclusive"],
        )
        self.assertEqual((inc_metrics["tn"], inc_metrics["tp"], inc_metrics["n_inconclusive"]), (1, 1, 1))

        # 2. Misspelled / contradictory prediction status rejected in aggregation and evaluation helpers
        valid_meta = pd.DataFrame(
            [
                {
                    "image_id": "D_1",
                    "document_group_id": "G_1",
                    "institution_id": "I1",
                    "template_id": "T1",
                    "source_type": "synthetic_genuine",
                    "authenticity": "  Genuine  ",
                    "manipulation_type": "none",
                    "document_type": "semester_marksheet",
                    "split": "test",
                    "eval_protocol": "familiar_institution_unseen_group",
                    "file_relpath": "nested/sub/doc_ok.png",
                    "sha256": "sha1",
                },
                {
                    "image_id": "D_2",
                    "document_group_id": "G_2",
                    "institution_id": "I1",
                    "template_id": "T1",
                    "source_type": "controlled_manipulated",
                    "authenticity": " MANIPULATED ",
                    "manipulation_type": "marks_alteration",
                    "document_type": "semester_marksheet",
                    "split": "test",
                    "eval_protocol": "familiar_institution_unseen_group",
                    "file_relpath": "nested/sub/doc_ok2.png",
                    "sha256": "sha2",
                },
            ]
        )

        # Case & whitespace normalization on authenticity succeeds consistently across all evaluators
        ok_preds = {
            "D_1": {"pred_label": 0, "status": "Genuine-looking"},
            "D_2": {"pred_label": 1, "status": "Suspicious"},
        }
        doc_df, _ = aggregate_document_predictions(valid_meta, ok_preds)
        self.assertEqual(list(doc_df["authenticity"]), ["genuine", "manipulated"])

        single_ev = evaluate_single_protocol(valid_meta, ok_preds, "familiar_institution_unseen_group")
        self.assertEqual((single_ev["tn"], single_ev["tp"]), (1, 1))

        slice_ev = evaluate_slice_breakdown(valid_meta, ok_preds, "institution_id")
        self.assertEqual((int(slice_ev.iloc[0]["tn"]), int(slice_ev.iloc[0]["tp"])), (1, 1))

        for bad_pred in (
            {"pred_label": 0, "status": "Inconclsuive"},
            {"pred_label": 1, "status": "Unknown"},
            {"pred_label": 1, "status": "Genuine-looking"},
            {"pred_label": 0, "status": "Suspicious"},
            {"pred_label": 0, "status": ""},
        ):
            bad_preds = {"D_1": bad_pred, "D_2": {"pred_label": 1, "status": "Suspicious"}}
            with self.assertRaises(ValueError):
                aggregate_document_predictions(valid_meta, bad_preds)
            with self.assertRaises(ValueError):
                evaluate_single_protocol(valid_meta, bad_preds, "familiar_institution_unseen_group")
            with self.assertRaises(ValueError):
                evaluate_slice_breakdown(valid_meta, bad_preds, "institution_id")

        # 3. Unknown / missing authenticity values rejected (never mapped to genuine=0)
        for bad_auth in ("unknown", "fake", "", None, np.nan):
            bad_auth_df = valid_meta.copy()
            bad_auth_df.loc[0, "authenticity"] = bad_auth
            with self.subTest(bad_auth=bad_auth):
                with self.assertRaises(ValueError):
                    aggregate_document_predictions(bad_auth_df, ok_preds)
                with self.assertRaises(ValueError):
                    evaluate_single_protocol(bad_auth_df, ok_preds, "familiar_institution_unseen_group")
                with self.assertRaises(ValueError):
                    evaluate_slice_breakdown(bad_auth_df, ok_preds, "institution_id")

    # ------------------------------------------------------------------
    # 4. H1 — Frozen train/validation protocol consistency
    # ------------------------------------------------------------------
    def _split_row(
        self,
        image_id: str,
        group_id: str,
        dup_id: str,
        split: str = "unassigned",
        proto: object = "unassigned",
    ) -> dict[str, object]:
        return {
            "image_id": image_id,
            "source_id": "S1",
            "document_group_id": group_id,
            "institution_id": "I1",
            "template_id": "T1",
            "source_type": "synthetic_genuine",
            "authenticity": "genuine",
            "manipulation_type": "none",
            "document_type": "semester_marksheet",
            "image_format": "png",
            "resolution": "320x420",
            "split": split,
            "eval_protocol": proto,
            "duplicate_cluster_id": dup_id,
        }

    def test_h1_frozen_train_validation_and_test_require_consistent_eval_protocol(self):
        # Blank string, NaN, missing value, or conflicting eval_protocol on frozen train/validation raises ValueError
        for frozen_split in ("train", "validation"):
            wrong_proto = "validation" if frozen_split == "train" else "train"
            for bad_proto in ("", "   ", np.nan, None, "unassigned", wrong_proto, "BOGUS_PROTO"):
                with self.subTest(frozen_split=frozen_split, bad_proto=bad_proto):
                    # Both single frozen row and mixed unit with valid sibling must fail loudly
                    mixed_unit = pd.DataFrame(
                        [
                            self._split_row("F_1", "G_1", "D_1", split=frozen_split, proto=frozen_split),
                            self._split_row("F_2", "G_1", "D_2", split=frozen_split, proto=bad_proto),
                        ]
                    )
                    with self.assertRaises(ValueError):
                        assign_splits(mixed_unit)

            # Omitted eval_protocol column on an already-frozen train/validation table also raises
            omitted_col_df = pd.DataFrame(
                [self._split_row("F_ONLY", "G_ONLY", "D_ONLY", split=frozen_split, proto=frozen_split)]
            ).drop(columns=["eval_protocol"])
            with self.assertRaises(ValueError):
                assign_splits(omitted_col_df)

        # Valid frozen train/validation rows paired with unassigned sibling inherit cleanly and validate
        valid_inc = pd.DataFrame(
            [
                self._split_row("V_1", "G_OK", "D_OK", split="validation", proto="validation"),
                self._split_row("V_2", "G_OK", "D_OK", split="unassigned", proto="unassigned"),
                self._split_row("T_1", "G_TR", "D_TR", split="train", proto="train"),
                self._split_row("T_2", "G_TR", "D_TR", split="unassigned", proto=""),
            ]
        )
        res = assign_splits(valid_inc)
        self.assertEqual(list(res["split"]), ["validation", "validation", "train", "train"])
        self.assertEqual(list(res["eval_protocol"]), ["validation", "validation", "train", "train"])


if __name__ == "__main__":
    unittest.main()

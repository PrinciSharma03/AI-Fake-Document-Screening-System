"""Regression tests for Stage 2.1 Adversarial Audit Defect Repairs (H1–H4)."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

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
)


def _make_pdf(path: Path, n_pages: int, label: str = "Doc") -> None:
    doc = pymupdf.open()
    for i in range(1, n_pages + 1):
        page = doc.new_page(width=595, height=842)
        page.insert_text(
            (48, 72),
            f"{label} Page {i} Statement of Marks Subject Total Pass",
            fontsize=12,
        )
    doc.save(path)
    doc.close()


class Stage21AuditDefectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls.temp_dir.name)

        cls.img_a = cls.tmp / "doc_a.png"
        Image.new("RGB", (320, 420), (242, 244, 246)).save(cls.img_a, format="PNG")

        cls.img_a_copy = cls.tmp / "doc_a_copy.png"
        cls.img_a_copy.write_bytes(cls.img_a.read_bytes())

        cls.pdf_one = cls.tmp / "one_page.pdf"
        _make_pdf(cls.pdf_one, 1, label="OnePage")

        cls.pdf_two = cls.tmp / "two_page.pdf"
        _make_pdf(cls.pdf_two, 2, label="TwoPage")

        cls.rendered_ok = cls.tmp / "two_page_p001.png"
        Image.new("RGB", (320, 420), (240, 240, 240)).save(cls.rendered_ok, format="PNG")

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    # ------------------------------------------------------------------
    # H1: Duplicate DataFrame index labels & invalid test eval_protocol
    # ------------------------------------------------------------------
    def _row(self, image_id: str, group_id: str, dup_id: str, split: str = "unassigned", proto: str = "unassigned") -> dict[str, str]:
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

    def test_h1_duplicate_indexes_do_not_merge_unrelated_units_and_preserve_index_order(self):
        # 1. Two unrelated rows with duplicate index [0, 0], one frozen train and one frozen test.
        df_train = pd.DataFrame([self._row("IMG_TR", "GRP_TR", "DUP_TR", "train", "train")])
        df_test = pd.DataFrame([self._row("IMG_TE", "GRP_TE", "DUP_TE", "test", "familiar_institution_unseen_group")])
        dup_idx_frozen = pd.concat([df_train, df_test])  # index=[0, 0]
        res_frozen = assign_splits(dup_idx_frozen)
        self.assertEqual(list(res_frozen.index), [0, 0])
        self.assertEqual(list(res_frozen["image_id"]), ["IMG_TR", "IMG_TE"])
        self.assertEqual(list(res_frozen["split"]), ["train", "test"])
        self.assertEqual(list(res_frozen["eval_protocol"]), ["train", "familiar_institution_unseen_group"])

        # 2. Unassigned unrelated rows with duplicate indexes stay independent (test ratio selects some test, some train).
        parts = [
            pd.DataFrame([self._row(f"U_{i}", f"G_{i}", f"D_{i}")], index=[7])
            for i in range(1, 9)
        ]
        dup_unassigned = pd.concat(parts)  # all have index label 7!
        res_unassigned = assign_splits(dup_unassigned, val_ratio=0.25, test_ratio=0.25, seed=42)
        self.assertEqual(list(res_unassigned.index), [7] * 8)
        self.assertEqual(list(res_unassigned["image_id"]), [f"U_{i}" for i in range(1, 9)])
        self.assertEqual(set(res_unassigned["split"]), {"train", "validation", "test"})

        # 3. Same leakage unit with duplicate index labels stays together.
        same_unit = pd.concat(
            [
                pd.DataFrame([self._row("S_1", "G_SAME", "D_S1", "test", "familiar_institution_unseen_group")], index=[42]),
                pd.DataFrame([self._row("S_2", "G_SAME", "D_S2", "unassigned", "unassigned")], index=[42]),
            ]
        )
        res_same = assign_splits(same_unit)
        self.assertEqual(list(res_same.index), [42, 42])
        self.assertEqual(list(res_same["split"]), ["test", "test"])
        self.assertEqual(list(res_same["eval_protocol"]), ["familiar_institution_unseen_group", "familiar_institution_unseen_group"])

    def test_h1_existing_test_row_with_blank_or_invalid_eval_protocol_raises(self):
        blank_proto = pd.DataFrame(
            [
                self._row("T_1", "G_1", "D_1", split="test", proto=""),
                self._row("T_2", "G_1", "D_2", split="unassigned", proto="unassigned"),
            ]
        )
        with self.assertRaises(ValueError):
            assign_splits(blank_proto)

        bad_proto = pd.DataFrame(
            [
                self._row("T_1", "G_1", "D_1", split="test", proto="BOGUS_PROTO"),
                self._row("T_2", "G_1", "D_2", split="unassigned", proto="unassigned"),
            ]
        )
        with self.assertRaises(ValueError):
            assign_splits(bad_proto)

    # ------------------------------------------------------------------
    # H2: Schema validation edge cases
    # ------------------------------------------------------------------
    def _schema_row(self, **overrides) -> dict[str, object]:
        row: dict[str, object] = {
            "image_id": "R1",
            "source_id": "S1",
            "document_group_id": "G1",
            "institution_id": "I1",
            "template_id": "T1",
            "source_type": "synthetic_genuine",
            "authenticity": "genuine",
            "manipulation_type": "none",
            "document_type": "semester_marksheet",
            "image_format": "digital_pdf",
            "resolution": "1653x2339",
            "split": "train",
            "eval_protocol": "train",
            "file_relpath": str(self.pdf_two),
            "rendered_path": str(self.rendered_ok),
            "pdf_kind": "digital_text",
            "page_count": 2,
            "page_index": 1,
            "dpi": 200,
        }
        row.update(overrides)
        return row

    def test_h2_nan_promoted_integer_floats_accepted_and_invalid_numerics_rejected(self):
        # 1. Mixed DataFrame where NaN promotes numeric columns (2.0, 1.0, 200.0) passes cleanly.
        mixed_df = pd.DataFrame(
            [
                self._schema_row(image_id="PDF_P1", page_count=2, page_index=1, dpi=200),
                self._schema_row(
                    image_id="IMG_2",
                    document_group_id="G2",
                    image_format="png",
                    resolution="320x420",
                    file_relpath=str(self.img_a),
                    rendered_path="",
                    pdf_kind="none",
                    page_count=np.nan,
                    page_index=np.nan,
                    dpi=np.nan,
                ),
            ]
        )
        self.assertEqual(mixed_df["page_count"].dtype, np.float64)
        rep = validate_metadata_dataframe(mixed_df, root_dir=self.tmp, check_files=True)
        self.assertTrue(rep.valid, rep.errors)

        # 2. Reject non-integral float, booleans, zero, negative, NaN on PDF page_count, and inf.
        for bad_field, bad_val in [
            ("page_count", 2.5),
            ("page_index", True),
            ("dpi", False),
            ("page_count", 0),
            ("dpi", -10),
            ("page_count", np.nan),
            ("dpi", math.inf),
            ("page_index", -math.inf),
        ]:
            bad_df = pd.DataFrame([self._schema_row(**{bad_field: bad_val})])
            rep_bad = validate_metadata_dataframe(bad_df, root_dir=self.tmp, check_files=False)
            self.assertFalse(rep_bad.valid, f"Expected {bad_field}={bad_val!r} to be rejected")

    def test_h2_duplicate_pdf_page_missing_rendered_path_and_synthetic_external(self):
        # 1. Duplicate (file_relpath, page_index) for same PDF rejected.
        dup_page_df = pd.DataFrame(
            [
                self._schema_row(image_id="P_1", page_count=2, page_index=1),
                self._schema_row(image_id="P_2", page_count=2, page_index=1),
            ]
        )
        rep_dup_pg = validate_metadata_dataframe(dup_page_df, root_dir=self.tmp, check_files=False)
        self.assertFalse(rep_dup_pg.valid)
        self.assertTrue(any("duplicate page_index=1" in e for e in rep_dup_pg.errors))

        # 2. Missing rendered_path PNG rejected when check_files=True.
        missing_ren_df = pd.DataFrame([self._schema_row(rendered_path=str(self.tmp / "nonexistent_p001.png"))])
        rep_ren = validate_metadata_dataframe(missing_ren_df, root_dir=self.tmp, check_files=True)
        self.assertFalse(rep_ren.valid)
        self.assertTrue(any("rendered page file does not exist" in e for e in rep_ren.errors))

        # 3. synthetic_genuine + eval_protocol='external_real_world' rejected at schema validation time.
        syn_ext_df = pd.DataFrame(
            [
                self._schema_row(
                    source_type="synthetic_genuine",
                    split="test",
                    eval_protocol="external_real_world",
                )
            ]
        )
        rep_ext = validate_metadata_dataframe(syn_ext_df, root_dir=self.tmp, check_files=False)
        self.assertFalse(rep_ext.valid)
        self.assertTrue(any("external_real_world" in e for e in rep_ext.errors))

    # ------------------------------------------------------------------
    # H3: Strict binary prediction-label validation
    # ------------------------------------------------------------------
    def test_h3_strict_binary_label_validation_rejects_floats_bools_strings_and_nonfinite(self):
        # Valid integer labels (including numpy integers) pass.
        ok = compute_binary_screening_metrics(
            [0, np.int64(1)],
            [np.int64(0), 1],
            statuses=["Genuine-looking", "Suspicious"],
        )
        self.assertEqual((ok["tn"], ok["tp"]), (1, 1))

        page_df = pd.DataFrame(
            [
                {
                    "image_id": "IMG_CHECK",
                    "document_group_id": "G_CHK",
                    "institution_id": "I1",
                    "template_id": "T1",
                    "source_type": "synthetic_genuine",
                    "authenticity": "genuine",
                    "manipulation_type": "none",
                    "document_type": "semester_marksheet",
                    "file_relpath": "doc.png",
                    "sha256": "abc123",
                }
            ]
        )

        invalid_labels: list[object] = [
            0.85,
            1.5,
            1.0,
            True,
            False,
            "0",
            "1",
            "Suspicious",
            np.nan,
            math.inf,
            -math.inf,
            None,
        ]
        for bad in invalid_labels:
            with self.subTest(bad_label=bad):
                with self.assertRaises(ValueError):
                    compute_binary_screening_metrics([1], [bad], statuses=["Suspicious"])
                with self.assertRaises(ValueError):
                    aggregate_document_predictions(
                        page_df,
                        {"IMG_CHECK": {"pred_label": bad, "status": "Suspicious"}},
                    )

    # ------------------------------------------------------------------
    # H4: Explicit base-ID collision & incremental duplicate_status sync
    # ------------------------------------------------------------------
    def test_h4_explicit_one_page_vs_multipage_base_id_collision_caught_before_commit(self):
        reg_dir = self.tmp / "h4_base_collision_renders"
        reg_dir.mkdir(exist_ok=True)
        manifest_path = self.tmp / "h4_base_collision.csv"

        # Step 1: Register a 1-page image with explicit image_id="DOC_A"
        first_df = register_documents_to_manifest(
            [
                {
                    "image_id": "DOC_A",
                    "source_id": "S1",
                    "document_group_id": "G_A1",
                    "institution_id": "I1",
                    "template_id": "T1",
                    "source_type": "synthetic_genuine",
                    "authenticity": "genuine",
                    "manipulation_type": "none",
                    "document_type": "semester_marksheet",
                    "file_path": str(self.img_a),
                }
            ],
            root_dir=self.tmp,
            render_output_dir=reg_dir,
            output_manifest_path=manifest_path,
        )
        prev_manifest_bytes = manifest_path.read_bytes()

        # Step 2: New 2-page PDF requesting explicit image_id="DOC_A" MUST fail BEFORE committing PNGs.
        with self.assertRaises(ValueError):
            register_documents_to_manifest(
                [
                    {
                        "image_id": "DOC_A",
                        "source_id": "S1",
                        "document_group_id": "G_A2",
                        "institution_id": "I1",
                        "template_id": "T1",
                        "source_type": "synthetic_genuine",
                        "authenticity": "genuine",
                        "manipulation_type": "none",
                        "document_type": "consolidated_transcript",
                        "file_path": str(self.pdf_two),
                    }
                ],
                root_dir=self.tmp,
                render_output_dir=reg_dir,
                existing_manifest_df=first_df,
                output_manifest_path=manifest_path,
            )
        self.assertEqual(list(reg_dir.iterdir()), [])
        self.assertEqual(manifest_path.read_bytes(), prev_manifest_bytes)

        # Also check reverse direction: existing 2-page DOC_B -> new 1-page DOC_B fails before commit.
        second_df = register_documents_to_manifest(
            [
                {
                    "image_id": "DOC_B",
                    "source_id": "S1",
                    "document_group_id": "G_B1",
                    "institution_id": "I1",
                    "template_id": "T1",
                    "source_type": "synthetic_genuine",
                    "authenticity": "genuine",
                    "manipulation_type": "none",
                    "document_type": "consolidated_transcript",
                    "file_path": str(self.pdf_two),
                }
            ],
            root_dir=self.tmp,
            render_output_dir=reg_dir,
            existing_manifest_df=first_df,
            output_manifest_path=manifest_path,
        )
        rendered_before = sorted(p.name for p in reg_dir.iterdir())
        with self.assertRaises(ValueError):
            register_documents_to_manifest(
                [
                    {
                        "image_id": "DOC_B",
                        "source_id": "S1",
                        "document_group_id": "G_B2",
                        "institution_id": "I1",
                        "template_id": "T1",
                        "source_type": "synthetic_genuine",
                        "authenticity": "genuine",
                        "manipulation_type": "none",
                        "document_type": "semester_marksheet",
                        "file_path": str(self.pdf_one),
                    }
                ],
                root_dir=self.tmp,
                render_output_dir=reg_dir,
                existing_manifest_df=second_df,
                output_manifest_path=manifest_path,
            )
        self.assertEqual(sorted(p.name for p in reg_dir.iterdir()), rendered_before)

    def test_h4_incremental_duplicate_cluster_updates_existing_member_status(self):
        # Batch 1: single image -> starts with duplicate_status='unique'
        batch1 = register_documents_to_manifest(
            [
                {
                    "image_id": "OLD_1",
                    "source_id": "S1",
                    "document_group_id": "G_OLD",
                    "institution_id": "I1",
                    "template_id": "T1",
                    "source_type": "synthetic_genuine",
                    "authenticity": "genuine",
                    "manipulation_type": "none",
                    "document_type": "semester_marksheet",
                    "file_path": str(self.img_a),
                }
            ],
            root_dir=self.tmp,
            render_output_dir=self.tmp / "h4_dup_sync",
        )
        self.assertEqual(batch1.loc[0, "duplicate_status"], "unique")
        old_cid = batch1.loc[0, "duplicate_cluster_id"]

        # Batch 2: exact copy joins OLD_1's cluster -> BOTH OLD_1 and NEW_1 must be 'confirmed_duplicate'
        batch2 = register_documents_to_manifest(
            [
                {
                    "image_id": "NEW_1",
                    "source_id": "S1",
                    "document_group_id": "G_NEW",
                    "institution_id": "I1",
                    "template_id": "T1",
                    "source_type": "synthetic_genuine",
                    "authenticity": "genuine",
                    "manipulation_type": "none",
                    "document_type": "semester_marksheet",
                    "file_path": str(self.img_a_copy),
                }
            ],
            root_dir=self.tmp,
            render_output_dir=self.tmp / "h4_dup_sync",
            existing_manifest_df=batch1,
        )
        statuses = batch2.set_index("image_id")["duplicate_status"].to_dict()
        cids = batch2.set_index("image_id")["duplicate_cluster_id"].to_dict()
        self.assertEqual(cids["OLD_1"], old_cid)
        self.assertEqual(cids["NEW_1"], old_cid)
        self.assertEqual(statuses["OLD_1"], "confirmed_duplicate")
        self.assertEqual(statuses["NEW_1"], "confirmed_duplicate")


if __name__ == "__main__":
    unittest.main()

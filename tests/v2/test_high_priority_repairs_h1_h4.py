"""Regression tests for Stage 2 High-Priority Repairs (H1, H2, H3, and H4)."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pymupdf
from PIL import Image

from src.v2.dataset.ingest_manifest import register_documents_to_manifest
from src.v2.dataset.schema import normalize_metadata_dataframe, validate_metadata_dataframe
from src.v2.dataset.split_dataset import (
    assign_splits,
    compute_leakage_unit_ids,
    reset_splits_for_migration,
)
from src.v2.evaluation.protocols import (
    aggregate_document_predictions,
    compute_binary_screening_metrics,
    evaluate_protocols_separately,
    evaluate_single_protocol,
    evaluate_slice_breakdown,
)
from src.v2.ingestion.document_loader import CorruptedDocumentError, ingest_document


def _make_pdf(path: Path, page_sizes: list[tuple[int, int]], label: str = "Document") -> None:
    doc = pymupdf.open()
    for idx, (w, h) in enumerate(page_sizes, start=1):
        page = doc.new_page(width=w, height=h)
        page.insert_text(
            (40, 60),
            f"{label} Page {idx} Statement of Marks Subjects Total Pass",
            fontsize=12,
        )
    doc.save(path)
    doc.close()


class HighPriorityRepairsH1ToH4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls.temp_dir.name)

        cls.sample_png = cls.tmp / "sample_ok.png"
        Image.new("RGB", (320, 420), (240, 242, 245)).save(cls.sample_png, format="PNG")

        cls.multi_ok_pdf = cls.tmp / "multi_ok.pdf"
        _make_pdf(cls.multi_ok_pdf, [(595, 842), (595, 842)], label="MultiOK")

        cls.multi_copy_pdf = cls.tmp / "multi_ok_copy.pdf"
        cls.multi_copy_pdf.write_bytes(cls.multi_ok_pdf.read_bytes())

        cls.multi_fail_p2_pdf = cls.tmp / "multi_fail_p2.pdf"
        # Page 1 valid at 200 DPI (>200x200), Page 2 too tiny (20x20 pt -> 55x55 px < 200x200).
        _make_pdf(cls.multi_fail_p2_pdf, [(595, 842), (20, 20)], label="FailP2")

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    # ------------------------------------------------------------------
    # H1: Deterministic IDs and stable split assignments
    # ------------------------------------------------------------------
    def _sample_unassigned_df(self, count: int = 12) -> pd.DataFrame:
        rows = []
        for idx in range(1, count + 1):
            grp = f"GRP_{idx:03d}"
            rows.append(
                {
                    "image_id": f"{grp}_G",
                    "source_id": "SYN_SRC",
                    "document_group_id": grp,
                    "institution_id": "INST_A",
                    "template_id": "TMPL_1",
                    "source_type": "synthetic_genuine",
                    "authenticity": "genuine",
                    "manipulation_type": "none",
                    "document_type": "semester_marksheet",
                    "image_format": "png",
                    "resolution": "320x420",
                    "split": "unassigned",
                    "duplicate_cluster_id": f"DUP_{idx:03d}",
                }
            )
            rows.append(
                {
                    "image_id": f"{grp}_M",
                    "source_id": "CTRL_SRC",
                    "document_group_id": grp,
                    "institution_id": "INST_A",
                    "template_id": "TMPL_1",
                    "source_type": "controlled_manipulated",
                    "authenticity": "manipulated",
                    "manipulation_type": "marks_alteration",
                    "document_type": "semester_marksheet",
                    "image_format": "png",
                    "resolution": "320x420",
                    "split": "unassigned",
                    "duplicate_cluster_id": f"DUP_{idx:03d}_M",
                }
            )
        return pd.DataFrame(rows)

    def test_h1_row_order_independence_for_unit_ids_and_splits(self):
        orig = self._sample_unassigned_df(12)
        reversed_df = orig.iloc[::-1].reset_index(drop=True)
        rng = np.random.default_rng(999)
        shuffled_df = orig.iloc[rng.permutation(len(orig))].reset_index(drop=True)

        u_orig = pd.Series(compute_leakage_unit_ids(orig).values, index=orig["image_id"]).to_dict()
        u_rev = pd.Series(compute_leakage_unit_ids(reversed_df).values, index=reversed_df["image_id"]).to_dict()
        u_shuf = pd.Series(compute_leakage_unit_ids(shuffled_df).values, index=shuffled_df["image_id"]).to_dict()

        self.assertEqual(u_orig, u_rev)
        self.assertEqual(u_orig, u_shuf)
        self.assertTrue(all(v.startswith("LUNIT_") for v in u_orig.values()))
        # Different unrelated groups must remain distinct units.
        self.assertEqual(len(set(u_orig.values())), 12)

        s_orig = assign_splits(orig, val_ratio=0.2, test_ratio=0.2, seed=42)
        s_rev = assign_splits(reversed_df, val_ratio=0.2, test_ratio=0.2, seed=42)
        s_shuf = assign_splits(shuffled_df, val_ratio=0.2, test_ratio=0.2, seed=42)

        map_orig = s_orig.set_index("image_id")[["split", "eval_protocol"]].to_dict("index")
        map_rev = s_rev.set_index("image_id")[["split", "eval_protocol"]].to_dict("index")
        map_shuf = s_shuf.set_index("image_id")[["split", "eval_protocol"]].to_dict("index")
        self.assertEqual(map_orig, map_rev)
        self.assertEqual(map_orig, map_shuf)

    def test_h1_preserves_existing_splits_and_detects_conflicts(self):
        initial = assign_splits(self._sample_unassigned_df(10), val_ratio=0.2, test_ratio=0.2, seed=42)
        frozen_map = initial.set_index("image_id")[["split", "eval_protocol"]].to_dict("index")

        # Add both a brand-new unassigned group AND a new benign copy joining existing GRP_001.
        extra_rows = pd.DataFrame(
            [
                {
                    "image_id": "GRP_001_BENIGN",
                    "source_id": "SYN_SRC",
                    "document_group_id": "GRP_001",
                    "institution_id": "INST_A",
                    "template_id": "TMPL_1",
                    "source_type": "synthetic_genuine",
                    "authenticity": "genuine",
                    "manipulation_type": "none",
                    "document_type": "semester_marksheet",
                    "image_format": "png",
                    "resolution": "320x420",
                    "split": "unassigned",
                    "duplicate_cluster_id": "DUP_001_B",
                },
                {
                    "image_id": "GRP_099_G",
                    "source_id": "SYN_SRC",
                    "document_group_id": "GRP_099",
                    "institution_id": "INST_A",
                    "template_id": "TMPL_1",
                    "source_type": "synthetic_genuine",
                    "authenticity": "genuine",
                    "manipulation_type": "none",
                    "document_type": "semester_marksheet",
                    "image_format": "png",
                    "resolution": "320x420",
                    "split": "unassigned",
                    "duplicate_cluster_id": "DUP_099",
                },
            ]
        )
        updated = assign_splits(pd.concat([initial, extra_rows], ignore_index=True), val_ratio=0.2, test_ratio=0.2, seed=42)
        updated_map = updated.set_index("image_id")[["split", "eval_protocol"]].to_dict("index")

        # All previously assigned records remain untouched.
        for img_id, prev_vals in frozen_map.items():
            self.assertEqual(updated_map[img_id], prev_vals)
        # New benign twin joined GRP_001's exact frozen split.
        self.assertEqual(updated_map["GRP_001_BENIGN"], frozen_map["GRP_001_G"])
        self.assertIn(updated_map["GRP_099_G"]["split"], {"train", "validation", "test"})

        # Silent overwrite via allow_resplit=True must be rejected; explicit migration works.
        with self.assertRaises(RuntimeError):
            assign_splits(initial, allow_resplit=True)
        with self.assertRaises(RuntimeError):
            reset_splits_for_migration(initial, reason="need resplit", confirm_reset=False)
        reset_df, mig_info = reset_splits_for_migration(initial, reason="schema v2.1 migration", confirm_reset=True)
        self.assertTrue((reset_df["split"] == "unassigned").all())
        self.assertEqual(mig_info["reset_rows"], len(initial))

        # Cross-split conflict between two frozen rows linked by a shared duplicate cluster fails safely.
        train_ids = initial[initial["split"] == "train"]["image_id"].tolist()
        test_ids = initial[initial["split"] == "test"]["image_id"].tolist()
        conflict_df = initial.copy()
        conflict_df.loc[conflict_df["image_id"] == train_ids[0], "duplicate_cluster_id"] = "DUP_CONFLICT"
        conflict_df.loc[conflict_df["image_id"] == test_ids[0], "duplicate_cluster_id"] = "DUP_CONFLICT"
        with self.assertRaises(ValueError):
            assign_splits(conflict_df)

    # ------------------------------------------------------------------
    # H2: Schema validation and normalization
    # ------------------------------------------------------------------
    def _valid_row(self, **overrides) -> dict[str, str]:
        row = {
            "image_id": "DOC_100",
            "source_id": "SRC_1",
            "document_group_id": "GRP_100",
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
            "file_relpath": str(self.sample_png),
            "pdf_kind": "none",
            "page_count": "1",
            "page_index": "1",
            "dpi": "200",
        }
        row.update(overrides)
        return row

    def test_h2_whitespace_normalization_and_schema_rejections(self):
        # 1. Valid manifest row passes
        self.assertTrue(validate_metadata_dataframe(pd.DataFrame([self._valid_row()]), root_dir=self.tmp, check_files=True).valid)

        # 2. Group IDs differing only by whitespace cannot bypass split leakage checks
        ws_leak = pd.DataFrame(
            [
                self._valid_row(image_id="A1", document_group_id="GRP_WS", split="train", eval_protocol="train"),
                self._valid_row(
                    image_id="A2",
                    document_group_id=" GRP_WS ",
                    source_type="controlled_manipulated",
                    authenticity="manipulated",
                    manipulation_type="marks_alteration",
                    split="test",
                    eval_protocol="familiar_institution_unseen_group",
                ),
            ]
        )
        rep_ws = validate_metadata_dataframe(ws_leak, root_dir=self.tmp, check_files=False)
        self.assertFalse(rep_ws.valid)
        self.assertTrue(any("leakage" in err.lower() for err in rep_ws.errors))

        # 3. Duplicate image_ids after normalization rejected
        dup_norm = pd.DataFrame(
            [
                self._valid_row(image_id="DOC_X"),
                self._valid_row(image_id="  DOC_X  "),
            ]
        )
        rep_dup = validate_metadata_dataframe(dup_norm, root_dir=self.tmp, check_files=False)
        self.assertFalse(rep_dup.valid)
        self.assertTrue(any("normalization" in err for err in rep_dup.errors))

        # 4. Missing or blank whitespace-only group ID rejected
        blank_grp = pd.DataFrame([self._valid_row(document_group_id="   ")])
        self.assertFalse(validate_metadata_dataframe(blank_grp, root_dir=self.tmp, check_files=False).valid)

        # 5. Unsupported eval_protocol rejected
        bad_proto = pd.DataFrame([self._valid_row(eval_protocol="BOGUS_PROTOCOL")])
        self.assertFalse(validate_metadata_dataframe(bad_proto, root_dir=self.tmp, check_files=False).valid)

        # 6. Incompatible source_type / authenticity / manipulation_type rejected
        syn_manip = pd.DataFrame(
            [self._valid_row(source_type="synthetic_genuine", authenticity="manipulated", manipulation_type="marks_alteration")]
        )
        self.assertFalse(validate_metadata_dataframe(syn_manip, root_dir=self.tmp, check_files=False).valid)

        # 7. File extension / format / pdf_kind mismatch rejected
        fmt_mismatch = pd.DataFrame([self._valid_row(image_format="digital_pdf", file_relpath=str(self.sample_png), pdf_kind="digital_text")])
        self.assertFalse(validate_metadata_dataframe(fmt_mismatch, root_dir=self.tmp, check_files=False).valid)

        # 8. Invalid page metadata rejected (page_index > page_count, page_count=2 on png, inconsistent sibling page_count)
        bad_page_idx = pd.DataFrame(
            [
                self._valid_row(
                    image_format="digital_pdf",
                    file_relpath=str(self.multi_ok_pdf),
                    pdf_kind="digital_text",
                    page_count="2",
                    page_index="3",
                )
            ]
        )
        self.assertFalse(validate_metadata_dataframe(bad_page_idx, root_dir=self.tmp, check_files=False).valid)

        bad_img_pages = pd.DataFrame([self._valid_row(page_count="2", page_index="1")])
        self.assertFalse(validate_metadata_dataframe(bad_img_pages, root_dir=self.tmp, check_files=False).valid)

        normed = normalize_metadata_dataframe(pd.DataFrame([self._valid_row(image_id=" DOC_1 ", institution_id=" INST_9 ")]))
        self.assertEqual(normed.loc[0, "image_id"], "DOC_1")
        self.assertEqual(normed.loc[0, "institution_id"], "INST_9")

    # ------------------------------------------------------------------
    # H3: Evaluation metrics, Inconclusive exclusion, coverage, multi-page aggregation
    # ------------------------------------------------------------------
    def test_h3_inconclusive_exclusion_coverage_single_class_and_empty_protocols(self):
        # 1. Binary + Inconclusive coverage & exclusion
        m = compute_binary_screening_metrics(
            y_true=[0, 0, 0, 1, 1, 1],
            y_pred=[0, 1, 1, 1, 0, None],
            statuses=["Genuine-looking", "Suspicious", "Inconclusive", "Suspicious", "Genuine-looking", "Inconclusive"],
        )
        self.assertEqual(m["n_total_documents"], 6)
        self.assertEqual(m["n_binary_evaluated"], 4)
        self.assertEqual(m["n_inconclusive"], 2)
        self.assertEqual(m["tn"] + m["fp"] + m["fn"] + m["tp"], m["n_binary_evaluated"])
        self.assertEqual((m["tn"], m["fp"], m["fn"], m["tp"]), (1, 1, 1, 1))
        self.assertAlmostEqual(m["coverage_rate"], 4 / 6, places=4)
        self.assertAlmostEqual(m["coverage_pct"], 66.67, places=2)
        self.assertAlmostEqual(m["inconclusive_rate"], 2 / 6, places=4)
        self.assertAlmostEqual(m["false_positive_rate"], 0.5)

        # 2. All Inconclusive -> all binary metrics None, coverage 0.0
        m_all_inc = compute_binary_screening_metrics([0, 1], [1, 0], statuses=["Inconclusive", "Inconclusive"])
        self.assertEqual(m_all_inc["n_binary_evaluated"], 0)
        self.assertIsNone(m_all_inc["precision"])
        self.assertIsNone(m_all_inc["recall"])
        self.assertIsNone(m_all_inc["f1_score"])
        self.assertIsNone(m_all_inc["false_positive_rate"])
        self.assertEqual(m_all_inc["inconclusive_rate"], 1.0)

        # 3. Single-class genuine-only slice: recall and f1_score undefined (None), FPR valid
        m_gen_only = compute_binary_screening_metrics([0, 0, 0], [0, 0, 1], statuses=["Genuine-looking", "Genuine-looking", "Suspicious"])
        self.assertIsNone(m_gen_only["recall"])
        self.assertIsNone(m_gen_only["f1_score"])
        self.assertAlmostEqual(m_gen_only["false_positive_rate"], 1 / 3, places=4)

        # 4. Single-class manipulated-only slice via evaluate_slice_breakdown: FPR and precision None (no negatives!)
        manip_slice_df = pd.DataFrame(
            [
                {"image_id": "M1", "document_group_id": "GM1", "authenticity": "manipulated", "manipulation_type": "marks_alteration"},
                {"image_id": "M2", "document_group_id": "GM2", "authenticity": "manipulated", "manipulation_type": "marks_alteration"},
            ]
        )
        slice_table = evaluate_slice_breakdown(
            manip_slice_df,
            {"M1": {"pred_label": 1, "status": "Suspicious"}, "M2": {"pred_label": 0, "status": "Genuine-looking"}},
            "manipulation_type",
        )
        row = slice_table.iloc[0]
        self.assertIsNone(row["false_positive_rate"])
        self.assertIsNone(row["precision"])
        self.assertIsNone(row["f1_score"])
        self.assertAlmostEqual(row["recall"], 0.5)

        # 5. Empty/invalid protocol fails explicitly when requested
        partial_df = assign_splits(self._sample_unassigned_df(6), val_ratio=0.2, test_ratio=0.2, seed=42)
        partial_preds = {
            str(r["image_id"]): {"pred_label": 0, "status": "Genuine-looking"}
            for _, r in partial_df[partial_df["split"] == "test"].iterrows()
        }
        with self.assertRaises(ValueError):
            evaluate_single_protocol(partial_df, partial_preds, "unseen_institution")
        with self.assertRaises(ValueError):
            evaluate_protocols_separately(partial_df, partial_preds, allow_empty_protocols=False)

        partial_table = evaluate_protocols_separately(partial_df, partial_preds, allow_empty_protocols=True)
        ui_row = partial_table[partial_table["protocol"] == "unseen_institution"].iloc[0]
        self.assertEqual(ui_row["evaluation_status"], "invalid_empty_protocol")

    def test_h3_multipage_documents_evaluated_at_document_level(self):
        # 2 multi-page documents (each 2 pages = 4 page rows) + 1 single-page document = 3 documents total.
        df = pd.DataFrame(
            [
                # Doc 1: 2 pages genuine; page 1 Genuine-looking, page 2 Suspicious -> Doc 1 Suspicious (FP)
                {
                    "image_id": "MP1_P001",
                    "document_group_id": "G_MP1",
                    "institution_id": "I1",
                    "template_id": "T1",
                    "source_type": "synthetic_genuine",
                    "authenticity": "genuine",
                    "manipulation_type": "none",
                    "document_type": "consolidated_transcript",
                    "image_format": "digital_pdf",
                    "resolution": "1653x2339",
                    "split": "test",
                    "eval_protocol": "familiar_institution_unseen_group",
                    "file_relpath": "data/v2/raw/doc_mp1.pdf",
                    "sha256": "aaa111",
                    "page_count": "2",
                    "page_index": "1",
                },
                {
                    "image_id": "MP1_P002",
                    "document_group_id": "G_MP1",
                    "institution_id": "I1",
                    "template_id": "T1",
                    "source_type": "synthetic_genuine",
                    "authenticity": "genuine",
                    "manipulation_type": "none",
                    "document_type": "consolidated_transcript",
                    "image_format": "digital_pdf",
                    "resolution": "1653x2339",
                    "split": "test",
                    "eval_protocol": "familiar_institution_unseen_group",
                    "file_relpath": "data/v2/raw/doc_mp1.pdf",
                    "sha256": "aaa111",
                    "page_count": "2",
                    "page_index": "2",
                },
                # Doc 2: 2 pages manipulated; page 1 Genuine-looking, page 2 Suspicious -> Doc 2 Suspicious (TP)
                {
                    "image_id": "MP2_P001",
                    "document_group_id": "G_MP1",
                    "institution_id": "I1",
                    "template_id": "T1",
                    "source_type": "controlled_manipulated",
                    "authenticity": "manipulated",
                    "manipulation_type": "marks_alteration",
                    "document_type": "consolidated_transcript",
                    "image_format": "digital_pdf",
                    "resolution": "1653x2339",
                    "split": "test",
                    "eval_protocol": "familiar_institution_unseen_group",
                    "file_relpath": "data/v2/raw/doc_mp2.pdf",
                    "sha256": "bbb222",
                    "page_count": "2",
                    "page_index": "1",
                },
                {
                    "image_id": "MP2_P002",
                    "document_group_id": "G_MP1",
                    "institution_id": "I1",
                    "template_id": "T1",
                    "source_type": "controlled_manipulated",
                    "authenticity": "manipulated",
                    "manipulation_type": "marks_alteration",
                    "document_type": "consolidated_transcript",
                    "image_format": "digital_pdf",
                    "resolution": "1653x2339",
                    "split": "test",
                    "eval_protocol": "familiar_institution_unseen_group",
                    "file_relpath": "data/v2/raw/doc_mp2.pdf",
                    "sha256": "bbb222",
                    "page_count": "2",
                    "page_index": "2",
                },
                # Doc 3: 1 page genuine; page 1 Inconclusive -> Doc 3 Inconclusive
                {
                    "image_id": "SP3",
                    "document_group_id": "G_SP3",
                    "institution_id": "I1",
                    "template_id": "T1",
                    "source_type": "synthetic_genuine",
                    "authenticity": "genuine",
                    "manipulation_type": "none",
                    "document_type": "semester_marksheet",
                    "image_format": "png",
                    "resolution": "320x420",
                    "split": "test",
                    "eval_protocol": "familiar_institution_unseen_group",
                    "file_relpath": "data/v2/raw/doc_sp3.png",
                    "sha256": "ccc333",
                    "page_count": "1",
                    "page_index": "1",
                },
            ]
        )
        preds = {
            "MP1_P001": {"pred_label": 0, "status": "Genuine-looking"},
            "MP1_P002": {"pred_label": 1, "status": "Suspicious"},
            "MP2_P001": {"pred_label": 0, "status": "Genuine-looking"},
            "MP2_P002": {"pred_label": 1, "status": "Suspicious"},
            "SP3": {"pred_label": 1, "status": "Inconclusive"},
        }
        doc_df, _ = aggregate_document_predictions(df, preds)
        self.assertEqual(len(doc_df), 3)

        metrics = evaluate_single_protocol(df, preds, "familiar_institution_unseen_group")
        # 3 documents total (NOT 5 page rows!): 2 binary evaluated (1 FP, 1 TP) + 1 Inconclusive.
        self.assertEqual(metrics["n_total_documents"], 3)
        self.assertEqual(metrics["n_binary_evaluated"], 2)
        self.assertEqual(metrics["n_inconclusive"], 1)
        self.assertEqual((metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]), (0, 1, 0, 1))
        self.assertAlmostEqual(metrics["coverage_rate"], 2 / 3, places=4)
        self.assertAlmostEqual(metrics["inconclusive_rate"], 1 / 3, places=4)

    # ------------------------------------------------------------------
    # H4: Atomic PDF rendering and manifest registration
    # ------------------------------------------------------------------
    def test_h4_atomic_pdf_rendering_preserves_preexisting_files_and_source(self):
        target_dir = self.tmp / "h4_render_target"
        target_dir.mkdir(exist_ok=True)
        preexisting = target_dir / "keep_existing.png"
        preexisting.write_bytes(b"preexisting-file-bytes")

        orig_sha = hashlib.sha256(self.multi_fail_p2_pdf.read_bytes()).hexdigest()
        with self.assertRaises(CorruptedDocumentError):
            ingest_document(self.multi_fail_p2_pdf, render_output_dir=target_dir, save_rendered_pages=True)

        # Page 1 PNG must NOT be orphaned, preexisting file must remain intact, source PDF untouched.
        self.assertEqual([p.name for p in target_dir.iterdir()], ["keep_existing.png"])
        self.assertEqual(preexisting.read_bytes(), b"preexisting-file-bytes")
        self.assertEqual(hashlib.sha256(self.multi_fail_p2_pdf.read_bytes()).hexdigest(), orig_sha)

    def test_h4_transactional_registration_collisions_and_rollback(self):
        reg_render_dir = self.tmp / "h4_reg_renders"
        reg_render_dir.mkdir(exist_ok=True)
        keep_marker = reg_render_dir / "existing_render.png"
        keep_marker.write_bytes(b"existing-render")
        manifest_file = self.tmp / "h4_manifest.csv"

        # 1. Duplicate explicit image_id must fail BEFORE committing any PNGs
        bad_explicit_records = [
            {
                "image_id": "EXPLICIT_DUP",
                "source_id": "S1",
                "document_group_id": "G1",
                "institution_id": "I1",
                "template_id": "T1",
                "source_type": "synthetic_genuine",
                "authenticity": "genuine",
                "manipulation_type": "none",
                "document_type": "consolidated_transcript",
                "file_path": str(self.multi_ok_pdf),
            },
            {
                "image_id": "EXPLICIT_DUP",
                "source_id": "S1",
                "document_group_id": "G2",
                "institution_id": "I1",
                "template_id": "T1",
                "source_type": "synthetic_genuine",
                "authenticity": "genuine",
                "manipulation_type": "none",
                "document_type": "consolidated_transcript",
                "file_path": str(self.multi_copy_pdf),
            },
        ]
        with self.assertRaises(ValueError):
            register_documents_to_manifest(
                bad_explicit_records,
                root_dir=self.tmp,
                render_output_dir=reg_render_dir,
                output_manifest_path=manifest_file,
            )
        self.assertEqual([p.name for p in reg_render_dir.iterdir()], ["existing_render.png"])
        self.assertFalse(manifest_file.exists())

        # 2. Schema validation failure on second record rolls back first multi-page PDF renders cleanly
        bad_label_records = [
            {
                "source_id": "S1",
                "document_group_id": "G1",
                "institution_id": "I1",
                "template_id": "T1",
                "source_type": "synthetic_genuine",
                "authenticity": "genuine",
                "manipulation_type": "none",
                "document_type": "consolidated_transcript",
                "file_path": str(self.multi_ok_pdf),
            },
            {
                "source_id": "S1",
                "document_group_id": "G2",
                "institution_id": "I1",
                "template_id": "T1",
                "source_type": "synthetic_genuine",
                "authenticity": "manipulated",  # invalid!
                "manipulation_type": "marks_alteration",
                "document_type": "semester_marksheet",
                "file_path": str(self.sample_png),
            },
        ]
        with self.assertRaises(ValueError):
            register_documents_to_manifest(
                bad_label_records,
                root_dir=self.tmp,
                render_output_dir=reg_render_dir,
                output_manifest_path=manifest_file,
            )
        self.assertEqual([p.name for p in reg_render_dir.iterdir()], ["existing_render.png"])
        self.assertFalse(manifest_file.exists())

        # 3. Default image_id collision across two exact-duplicate multi-page PDFs disambiguates safely
        orig_pdf_sha = hashlib.sha256(self.multi_ok_pdf.read_bytes()).hexdigest()
        dup_default_records = [
            {
                "source_id": "S1",
                "document_group_id": "G10",
                "institution_id": "I1",
                "template_id": "T1",
                "source_type": "synthetic_genuine",
                "authenticity": "genuine",
                "manipulation_type": "none",
                "document_type": "consolidated_transcript",
                "file_path": str(self.multi_ok_pdf),
            },
            {
                "source_id": "S1",
                "document_group_id": "G11",
                "institution_id": "I1",
                "template_id": "T1",
                "source_type": "synthetic_genuine",
                "authenticity": "genuine",
                "manipulation_type": "none",
                "document_type": "consolidated_transcript",
                "file_path": str(self.multi_copy_pdf),
            },
        ]
        committed_df = register_documents_to_manifest(
            dup_default_records,
            root_dir=self.tmp,
            render_output_dir=reg_render_dir,
            output_manifest_path=manifest_file,
        )
        self.assertEqual(len(committed_df), 4)  # 2 PDFs x 2 pages each
        self.assertEqual(committed_df["image_id"].nunique(), 4)
        self.assertEqual(committed_df["rendered_path"].nunique(), 4)
        self.assertTrue(manifest_file.is_file())
        self.assertEqual(hashlib.sha256(self.multi_ok_pdf.read_bytes()).hexdigest(), orig_pdf_sha)

        # 4. Simulated failure during commit rolls back only newly created files, keeping manifest & preexisting files intact
        prev_manifest_bytes = manifest_file.read_bytes()
        before_files = sorted(p.name for p in reg_render_dir.iterdir())
        extra_ok_pdf = self.tmp / "extra_commit_fail.pdf"
        _make_pdf(extra_ok_pdf, [(595, 842)], label="ExtraRollback")
        extra_rec = [
            {
                "image_id": "ROLLBACK_PDF_1",
                "source_id": "S1",
                "document_group_id": "G99",
                "institution_id": "I1",
                "template_id": "T1",
                "source_type": "synthetic_genuine",
                "authenticity": "genuine",
                "manipulation_type": "none",
                "document_type": "semester_marksheet",
                "file_path": str(extra_ok_pdf),
            }
        ]
        with patch("src.v2.dataset.ingest_manifest.os.replace", side_effect=OSError("disk full simulated")):
            with self.assertRaises(OSError):
                register_documents_to_manifest(
                    extra_rec,
                    root_dir=self.tmp,
                    render_output_dir=reg_render_dir,
                    output_manifest_path=manifest_file,
                )
        after_files = sorted(p.name for p in reg_render_dir.iterdir())
        self.assertEqual(before_files, after_files)
        self.assertEqual(manifest_file.read_bytes(), prev_manifest_bytes)


if __name__ == "__main__":
    unittest.main()

"""Deterministic, leakage-safe dataset splitting and separate evaluation protocol partitioning."""

from __future__ import annotations

from collections import defaultdict
import hashlib
from typing import Iterable

import pandas as pd

from src.v2.config import EVALUATION_PROTOCOLS
from src.v2.dataset.schema import normalize_metadata_dataframe


def _connected_leakage_units(df: pd.DataFrame) -> pd.Series:
    """
    Merge normalized `document_group_id` and `duplicate_cluster_id` via Union-Find
    into deterministic, row-order-independent atomic leakage unit IDs (`LUNIT_<hash>`).
    """
    norm = normalize_metadata_dataframe(df)
    n = len(norm)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for col in ("document_group_id", "duplicate_cluster_id"):
        if col not in norm.columns:
            continue
        buckets: dict[str, list[int]] = defaultdict(list)
        for pos, val in enumerate(norm[col]):
            if val:
                buckets[val].append(pos)
        for positions in buckets.values():
            first = positions[0]
            for other in positions[1:]:
                union(first, other)

    components: dict[int, list[int]] = defaultdict(list)
    for pos in range(n):
        components[find(pos)].append(pos)

    pos_to_unit_id: dict[int, str] = {}
    has_grp = "document_group_id" in norm.columns
    has_dup = "duplicate_cluster_id" in norm.columns
    has_img = "image_id" in norm.columns

    for members in components.values():
        tokens: list[str] = []
        if has_grp:
            grp_vals = sorted({norm.iloc[p]["document_group_id"] for p in members if norm.iloc[p]["document_group_id"]})
            tokens.extend(f"grp:{v}" for v in grp_vals)
        if has_dup:
            dup_vals = sorted({norm.iloc[p]["duplicate_cluster_id"] for p in members if norm.iloc[p]["duplicate_cluster_id"]})
            tokens.extend(f"dup:{v}" for v in dup_vals)
        if not tokens and has_img:
            img_vals = sorted({norm.iloc[p]["image_id"] for p in members if norm.iloc[p]["image_id"]})
            tokens.extend(f"img:{v}" for v in img_vals)
        if not tokens:
            raise ValueError("Cannot derive deterministic leakage unit ID for records missing group, cluster, and image IDs.")

        digest = hashlib.sha256("|".join(tokens).encode("utf-8")).hexdigest()[:12]
        unit_id = f"LUNIT_{digest}"
        for pos in members:
            pos_to_unit_id[pos] = unit_id

    return pd.Series([pos_to_unit_id[p] for p in range(n)], index=df.index, dtype=str)


def compute_leakage_unit_ids(df: pd.DataFrame) -> pd.Series:
    """Return deterministic leakage unit IDs (`LUNIT_<hash>`) aligned to `df.index`."""
    return _connected_leakage_units(df)


def reset_splits_for_migration(
    df: pd.DataFrame,
    *,
    reason: str,
    confirm_reset: bool = False,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """
    Explicit, documented migration helper to clear frozen split assignments before re-splitting.

    Never called automatically; callers must provide a non-empty justification `reason` and
    `confirm_reset=True`.
    """
    if not confirm_reset:
        raise RuntimeError(
            "Split reset refused without confirm_reset=True. Existing splits must not be silently overwritten."
        )
    if not reason or not str(reason).strip():
        raise ValueError("A non-empty audit 'reason' is required to reset dataset splits.")

    work = normalize_metadata_dataframe(df)
    previous_counts = (
        work["split"].value_counts().to_dict() if "split" in work.columns else {}
    )
    work["split"] = "unassigned"
    work["eval_protocol"] = "unassigned"
    migration_info = {
        "reason": str(reason).strip(),
        "reset_rows": int(len(work)),
        "previous_split_counts": {str(k): int(v) for k, v in previous_counts.items()},
    }
    return work, migration_info


def validate_external_real_cohort(
    cohort_df: pd.DataFrame,
    train_val_df: pd.DataFrame | None = None,
) -> None:
    """
    Enforce consistent rules for the `external_real_world` evaluation cohort.

    Rules (shared identically by `assign_splits()` and `get_protocol_test_subset()`):
    - `synthetic_genuine` documents are strictly forbidden.
    - Allowed `source_type` values are `permissioned_real`, plus `controlled_manipulated`
      ONLY when paired inside the same `document_group_id` with a `permissioned_real` original.
    - `institution_id` and `source_id` values in `external_real_world` must be completely
      disjoint from `train` and `validation`.
    """
    if cohort_df.empty:
        return

    norm_cohort = normalize_metadata_dataframe(cohort_df)
    src_types = {v for v in norm_cohort["source_type"] if v}
    if "synthetic_genuine" in src_types:
        raise ValueError(
            "Protocol 'external_real_world' cannot contain synthetic_genuine documents."
        )

    allowed_src = {"permissioned_real", "controlled_manipulated"}
    unexpected = src_types - allowed_src
    if unexpected:
        raise ValueError(
            f"Protocol 'external_real_world' contains unsupported source_type(s): {sorted(unexpected)}"
        )

    for grp_id, grp_rows in norm_cohort.groupby("document_group_id"):
        grp_src = {v for v in grp_rows["source_type"] if v}
        if "permissioned_real" not in grp_src:
            raise ValueError(
                f"Document group '{grp_id}' in 'external_real_world' has source_type={sorted(grp_src)} "
                "without a paired permissioned_real original in the same document_group_id."
            )

    if train_val_df is not None and not train_val_df.empty:
        norm_tv = normalize_metadata_dataframe(train_val_df)
        overlap_inst = {v for v in norm_tv["institution_id"] if v} & {
            v for v in norm_cohort["institution_id"] if v
        }
        if overlap_inst:
            raise ValueError(
                f"Protocol 'external_real_world' shares institution_id(s) with train/validation: {sorted(overlap_inst)}"
            )

        overlap_src = {v for v in norm_tv["source_id"] if v} & {
            v for v in norm_cohort["source_id"] if v
        }
        if overlap_src:
            raise ValueError(
                f"Protocol 'external_real_world' shares source_id(s) with train/validation: {sorted(overlap_src)}"
            )


def assign_splits(
    df: pd.DataFrame,
    *,
    unseen_institutions: Iterable[str] = (),
    unseen_templates: Iterable[str] = (),
    external_real_sources: Iterable[str] = (),
    external_real_institutions: Iterable[str] = (),
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    allow_resplit: bool = False,
) -> pd.DataFrame:
    """
    Assign deterministic, leakage-safe train/validation/test splits and separate evaluation protocols.

    Enforces:
    - Unit IDs (`LUNIT_<hash>`) and assignments are strictly invariant to DataFrame row order.
    - Existing frozen `train`/`validation`/`test` assignments are never overwritten. Unassigned
      records added to an existing group/duplicate unit inherit its frozen split cleanly unless
      doing so violates held-out/external cohort rules (which raises an explicit ValueError).
    - Cross-split conflicts between existing frozen records fail loudly without modifying data.
    """
    if df.empty:
        raise ValueError("Cannot split an empty metadata table.")
    if not (0.0 <= val_ratio < 1.0 and 0.0 <= test_ratio < 1.0 and val_ratio + test_ratio < 1.0):
        raise ValueError("val_ratio and test_ratio must be >= 0 and sum to < 1.0.")
    if allow_resplit:
        raise RuntimeError(
            "allow_resplit=True is disabled so frozen assignments cannot be silently overwritten. "
            "Call reset_splits_for_migration(df, reason=..., confirm_reset=True) first if a full migration is intended."
        )

    original_index = df.index
    work = normalize_metadata_dataframe(df).reset_index(drop=True)
    if "split" not in work.columns:
        work["split"] = "unassigned"
    else:
        work["split"] = work["split"].replace("", "unassigned")

    if "eval_protocol" not in work.columns:
        work["eval_protocol"] = "unassigned"
    else:
        work["eval_protocol"] = work["eval_protocol"].replace("", "unassigned")

    work["_leakage_unit"] = _connected_leakage_units(work)
    held_inst = {str(x).strip() for x in unseen_institutions if str(x).strip()}
    held_tmpl = {str(x).strip() for x in unseen_templates if str(x).strip()}
    ext_sources = {str(x).strip() for x in external_real_sources if str(x).strip()}
    ext_insts = {str(x).strip() for x in external_real_institutions if str(x).strip()}

    unit_rows: dict[str, list[int]] = defaultdict(list)
    for pos, unit_id in enumerate(work["_leakage_unit"]):
        unit_rows[unit_id].append(pos)

    splits = work["split"].copy()
    protocols = work["eval_protocol"].copy()

    assigned_mask = work["split"].isin(["train", "validation", "test"])
    frozen_tv_insts = {v for v in work.loc[work["split"].isin(["train", "validation"]), "institution_id"] if v}
    frozen_tv_tmpls = {v for v in work.loc[work["split"].isin(["train", "validation"]), "template_id"] if v}
    frozen_tv_srcs = {v for v in work.loc[work["split"].isin(["train", "validation"]), "source_id"] if v}

    new_familiar_units: list[str] = []

    for unit_id in sorted(unit_rows.keys()):
        positions = unit_rows[unit_id]
        sub = work.iloc[positions]
        unit_insts = {v for v in sub["institution_id"] if v}
        unit_tmpls = {v for v in sub["template_id"] if v}
        unit_srcs = {v for v in sub["source_id"] if v}

        existing_sub = sub[sub["split"].isin(["train", "validation", "test"])]
        if not existing_sub.empty:
            existing_splits = sorted(set(existing_sub["split"]))
            if len(existing_splits) > 1:
                grps = sorted({v for v in sub["document_group_id"] if v})
                dups = sorted({v for v in sub["duplicate_cluster_id"] if v})
                raise ValueError(
                    f"Cross-split conflict in leakage unit {unit_id} "
                    f"(document_group_id={grps}, duplicate_cluster_id={dups}): "
                    f"existing records span multiple splits {existing_splits}. Existing assignments will not be overwritten."
                )

            frozen_split = existing_splits[0]
            existing_protos = sorted({p for p in existing_sub["eval_protocol"] if p and p != "unassigned"})
            if len(existing_protos) > 1:
                raise ValueError(
                    f"Cross-protocol conflict in leakage unit {unit_id}: {existing_protos}."
                )

            if frozen_split in {"train", "validation"}:
                invalid_tv_rows = existing_sub[existing_sub["eval_protocol"] != frozen_split]
                if not invalid_tv_rows.empty:
                    bad_vals = sorted(set(invalid_tv_rows["eval_protocol"]))
                    raise ValueError(
                        f"Existing split='{frozen_split}' row(s) in leakage unit {unit_id} have missing, blank, or "
                        f"invalid eval_protocol {bad_vals}. Expected '{frozen_split}'."
                    )
                frozen_proto = frozen_split
                if (ext_sources and (unit_srcs & ext_sources)) or (ext_insts and (unit_insts & ext_insts)):
                    raise ValueError(
                        f"Conflict in unit {unit_id}: new/existing record matches external_real_world rules, "
                        f"conflicting with existing frozen split='{frozen_split}'."
                    )
                if held_inst and (unit_insts & held_inst):
                    raise ValueError(
                        f"Conflict in unit {unit_id}: institution {sorted(unit_insts & held_inst)} is in "
                        f"unseen_institutions, conflicting with existing frozen split='{frozen_split}'."
                    )
                if held_tmpl and (unit_tmpls & held_tmpl):
                    raise ValueError(
                        f"Conflict in unit {unit_id}: template {sorted(unit_tmpls & held_tmpl)} is in "
                        f"unseen_templates, conflicting with existing frozen split='{frozen_split}'."
                    )
            else:
                # Existing split == 'test': fail clearly if any existing test row has blank/invalid eval_protocol.
                invalid_test_rows = existing_sub[~existing_sub["eval_protocol"].isin(EVALUATION_PROTOCOLS)]
                if not invalid_test_rows.empty:
                    bad_vals = sorted(set(invalid_test_rows["eval_protocol"]))
                    raise ValueError(
                        f"Existing split='test' row(s) in leakage unit {unit_id} have missing, blank, or "
                        f"invalid eval_protocol {bad_vals}. Expected one of {EVALUATION_PROTOCOLS}."
                    )
                frozen_proto = existing_protos[0]
                if frozen_proto == "external_real_world":
                    validate_external_real_cohort(sub)

            unassigned_positions = sub.index[sub["split"] == "unassigned"].tolist()
            if unassigned_positions:
                splits.loc[unassigned_positions] = frozen_split
                protocols.loc[unassigned_positions] = frozen_proto
            continue

        # Completely unassigned unit: route strictly to held-out protocols or familiar pool.
        if (ext_sources and (unit_srcs & ext_sources)) or (ext_insts and (unit_insts & ext_insts)):
            validate_external_real_cohort(sub)
            if (unit_insts & frozen_tv_insts) or (unit_srcs & frozen_tv_srcs):
                raise ValueError(
                    f"External unit {unit_id} overlaps frozen train/validation institution/source."
                )
            splits.loc[positions] = "test"
            protocols.loc[positions] = "external_real_world"
        elif held_inst and (unit_insts & held_inst):
            if unit_insts & frozen_tv_insts:
                raise ValueError(
                    f"Held-out institution(s) {sorted(unit_insts & frozen_tv_insts)} already exist in frozen train/validation."
                )
            splits.loc[positions] = "test"
            protocols.loc[positions] = "unseen_institution"
        elif held_tmpl and (unit_tmpls & held_tmpl):
            if unit_tmpls & frozen_tv_tmpls:
                raise ValueError(
                    f"Held-out template(s) {sorted(unit_tmpls & frozen_tv_tmpls)} already exist in frozen train/validation."
                )
            splits.loc[positions] = "test"
            protocols.loc[positions] = "unseen_template"
        else:
            new_familiar_units.append(unit_id)

    # Assign newly added familiar units deterministically via seeded unit-ID hash (row-order invariant).
    if new_familiar_units:
        strata: dict[str, list[str]] = defaultdict(list)
        for uid in new_familiar_units:
            sub = work.iloc[unit_rows[uid]]
            has_manip = "1" if (sub["authenticity"] == "manipulated").any() else "0"
            doc_types = sorted({v for v in sub["document_type"] if v})
            canonical_doc_type = doc_types[0] if doc_types else "unknown"
            strata[f"{has_manip}:{canonical_doc_type}"].append(uid)

        for stratum_key in sorted(strata.keys()):
            units = sorted(
                strata[stratum_key],
                key=lambda u: (hashlib.sha256(f"{seed}:{u}".encode("utf-8")).hexdigest(), u),
            )
            total_u = len(units)
            n_test = int(round(total_u * test_ratio)) if test_ratio > 0 else 0
            n_val = int(round(total_u * val_ratio)) if val_ratio > 0 else 0

            while n_test + n_val >= total_u and (n_test > 0 or n_val > 0):
                if n_val >= n_test and n_val > 0:
                    n_val -= 1
                elif n_test > 0:
                    n_test -= 1

            test_u = set(units[:n_test])
            val_u = set(units[n_test : n_test + n_val])
            for uid in units:
                positions = unit_rows[uid]
                if uid in test_u:
                    splits.loc[positions] = "test"
                    protocols.loc[positions] = "familiar_institution_unseen_group"
                elif uid in val_u:
                    splits.loc[positions] = "validation"
                    protocols.loc[positions] = "validation"
                else:
                    splits.loc[positions] = "train"
                    protocols.loc[positions] = "train"

    work["split"] = splits
    work["eval_protocol"] = protocols
    work = work.drop(columns=["_leakage_unit"])

    # Global post-split verification across both pre-existing and newly assigned rows.
    leak_report = verify_split_isolation(work)
    if leak_report["errors"]:
        raise ValueError(f"Split assignment failed isolation checks: {leak_report['errors']}")

    train_val_subset = work[work["split"].isin(["train", "validation"])]
    ext_subset = work[(work["split"] == "test") & (work["eval_protocol"] == "external_real_world")]
    validate_external_real_cohort(ext_subset, train_val_subset)

    if held_inst:
        ui_overlap = {v for v in train_val_subset["institution_id"] if v} & held_inst
        if ui_overlap:
            raise ValueError(f"Held-out unseen_institutions present in train/validation: {sorted(ui_overlap)}")

    if held_tmpl:
        ut_overlap = {v for v in train_val_subset["template_id"] if v} & held_tmpl
        if ut_overlap:
            raise ValueError(f"Held-out unseen_templates present in train/validation: {sorted(ut_overlap)}")

    # Ensure no pre-existing frozen row had its split altered.
    if assigned_mask.any():
        raw_norm = normalize_metadata_dataframe(df).reset_index(drop=True)
        prev_splits = raw_norm.loc[assigned_mask, "split"]
        curr_splits = work.loc[assigned_mask, "split"]
        if not prev_splits.equals(curr_splits):
            raise RuntimeError("Internal invariant violation: frozen split assignment was modified.")

    work.index = original_index
    return work


def verify_split_isolation(df: pd.DataFrame) -> dict[str, list[str]]:
    """Verify zero group or duplicate-cluster leakage across assigned splits using normalized IDs."""
    errors: list[str] = []
    norm = normalize_metadata_dataframe(df)
    assigned = norm[norm["split"].isin(["train", "validation", "test"])]
    if assigned.empty:
        return {"errors": ["No assigned train/validation/test rows found."]}

    for col in ("document_group_id", "duplicate_cluster_id"):
        if col not in assigned.columns:
            continue
        non_empty = assigned[assigned[col] != ""]
        if non_empty.empty:
            continue
        leaked = non_empty.groupby(col)["split"].nunique()
        bad = leaked[leaked > 1].index.tolist()
        if bad:
            errors.append(f"{col} spans multiple splits: {bad[:10]}")

    return {"errors": errors}


def get_protocol_test_subset(
    df: pd.DataFrame,
    protocol: str,
    *,
    require_eval_protocol_column: bool = True,
) -> pd.DataFrame:
    """
    Extract the strictly isolated test subset for one evaluation protocol and verify no leakage.

    Protocols are kept separate and never merged into one combined accuracy score.
    """
    if protocol not in EVALUATION_PROTOCOLS:
        raise ValueError(
            f"Unknown evaluation protocol '{protocol}'. Expected one of: {EVALUATION_PROTOCOLS}"
        )
    if require_eval_protocol_column and "eval_protocol" not in df.columns:
        raise ValueError("Metadata table is missing 'eval_protocol' column.")

    norm = normalize_metadata_dataframe(df)
    leak_report = verify_split_isolation(norm)
    if leak_report["errors"]:
        raise ValueError(f"Split leakage detected: {leak_report['errors']}")

    if "eval_protocol" in norm.columns:
        non_test_protocol = norm[
            (norm["eval_protocol"] == protocol) & (norm["split"] != "test")
        ]
        if not non_test_protocol.empty:
            raise ValueError(
                f"Evaluation protocol '{protocol}' cannot contain rows outside split='test'."
            )

    train_val = norm[norm["split"].isin(["train", "validation"])]
    subset = norm[(norm["split"] == "test") & (norm["eval_protocol"] == protocol)].copy()
    if subset.empty:
        return subset

    train_groups = {v for v in train_val["document_group_id"] if v}
    sub_groups = {v for v in subset["document_group_id"] if v}
    if train_groups & sub_groups:
        raise ValueError(
            f"Protocol '{protocol}' shares document_group_id with train/validation: {sorted(train_groups & sub_groups)[:10]}"
        )

    if "duplicate_cluster_id" in norm.columns:
        train_clusters = {c for c in train_val["duplicate_cluster_id"] if c}
        sub_clusters = {c for c in subset["duplicate_cluster_id"] if c}
        if train_clusters & sub_clusters:
            raise ValueError(
                f"Protocol '{protocol}' shares duplicate_cluster_id with train/validation."
            )

    if protocol == "unseen_institution":
        overlap_inst = {v for v in train_val["institution_id"] if v} & {
            v for v in subset["institution_id"] if v
        }
        if overlap_inst:
            raise ValueError(
                f"Protocol 'unseen_institution' has institutions also present in train/validation: {sorted(overlap_inst)}"
            )
    elif protocol == "unseen_template":
        overlap_tmpl = {v for v in train_val["template_id"] if v} & {
            v for v in subset["template_id"] if v
        }
        if overlap_tmpl:
            raise ValueError(
                f"Protocol 'unseen_template' has templates also present in train/validation: {sorted(overlap_tmpl)}"
            )
    elif protocol == "external_real_world":
        validate_external_real_cohort(subset, train_val)

    return subset


def summarize_evaluation_protocols(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize sample and group counts separately per evaluation protocol (never combined)."""
    rows = []
    norm = normalize_metadata_dataframe(df)
    for protocol in EVALUATION_PROTOCOLS:
        subset = get_protocol_test_subset(
            norm,
            protocol,
            require_eval_protocol_column="eval_protocol" in norm.columns,
        ) if "eval_protocol" in norm.columns else norm.iloc[0:0]
        rows.append(
            {
                "protocol": protocol,
                "n_rows": int(len(subset)),
                "n_groups": int(subset["document_group_id"].nunique()) if not subset.empty else 0,
                "n_institutions": int(subset["institution_id"].nunique()) if not subset.empty else 0,
                "n_templates": int(subset["template_id"].nunique()) if not subset.empty else 0,
                "n_genuine": int((subset["authenticity"] == "genuine").sum()) if not subset.empty else 0,
                "n_manipulated": int((subset["authenticity"] == "manipulated").sum()) if not subset.empty else 0,
            }
        )
    return pd.DataFrame(rows)

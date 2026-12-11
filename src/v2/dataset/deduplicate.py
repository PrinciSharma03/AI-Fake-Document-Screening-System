"""Conservative duplicate and near-duplicate detection for EduDoc E3 v2.

Separates:
1. Exact byte duplicates (`exact_sha256`)
2. Pixel-identical decoded images (`pixel_sha256`, e.g., stripped EXIF or PNG re-encode)
3. Strongly verified aligned near-duplicates (`phash` AND `dhash` candidate filter plus
   high-resolution 8x8 local block NCC confirmation to prevent merging distinct
   marksheets that share a template layout)
4. Uncertain perceptual matches (`manual_review`) flagged for human review without
   merging into confirmed `duplicate_cluster_id` groups or transitive chaining.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from src.v2.config import (
    DEFAULT_DHASH_MAX_DISTANCE,
    DEFAULT_PHASH_MAX_DISTANCE,
    DEFAULT_REVIEW_DHASH_MAX_DISTANCE,
    DEFAULT_REVIEW_PHASH_MAX_DISTANCE,
    DEFAULT_VERIFY_MEAN_BLOCK_NCC,
    DEFAULT_VERIFY_MIN_BLOCK_NCC,
    ROOT,
)
from src.v2.dataset.schema import normalize_metadata_dataframe


def compute_sha256(file_path: str | Path) -> str:
    """Return lowercase hexadecimal SHA-256 digest of file bytes."""
    path = Path(file_path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_pixel_sha256(image_path: str | Path) -> str:
    """Return SHA-256 of EXIF-normalized decoded RGB pixel bytes + dimensions."""
    with Image.open(image_path) as img:
        rgb = np.asarray(ImageOps.exif_transpose(img).convert("RGB"), dtype=np.uint8)
    h, w, c = rgb.shape
    header = f"RGB:{w}x{h}x{c}:".encode("ascii")
    return hashlib.sha256(header + rgb.tobytes()).hexdigest()


def _load_gray_array(image_path: str | Path) -> np.ndarray:
    with Image.open(image_path) as img:
        normalized = ImageOps.exif_transpose(img).convert("L")
        return np.asarray(normalized, dtype=np.uint8)


def _bits_to_hex(bits: np.ndarray) -> str:
    flat = bits.astype(np.uint8).ravel()
    value = 0
    for bit in flat:
        value = (value << 1) | int(bit)
    width = len(flat) // 4
    return f"{value:0{width}x}"


def compute_dhash(image_path: str | Path, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (dHash) as a 16-char hex string."""
    gray = _load_gray_array(image_path)
    resized = cv2.resize(
        gray,
        (hash_size + 1, hash_size),
        interpolation=cv2.INTER_AREA,
    )
    diff = resized[:, 1:] > resized[:, :-1]
    return _bits_to_hex(diff)


def compute_phash(image_path: str | Path, hash_size: int = 8, highfreq_factor: int = 4) -> str:
    """Compute a 64-bit DCT perceptual hash (pHash) as a 16-char hex string."""
    gray = _load_gray_array(image_path)
    img_size = hash_size * highfreq_factor
    resized = cv2.resize(
        gray,
        (img_size, img_size),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)
    dct = cv2.dct(resized)
    dct_low_freq = dct[:hash_size, :hash_size]
    # Exclude DC component (0, 0) so global brightness shifts cancel.
    ac_values = dct_low_freq.ravel()[1:]
    median_val = float(np.median(ac_values))
    bits = dct_low_freq > median_val
    return _bits_to_hex(bits)


def hamming_distance(hex_a: str, hex_b: str) -> int:
    """Return Hamming distance between two equal-length hex hash strings."""
    if not isinstance(hex_a, str) or not isinstance(hex_b, str) or not hex_a or not hex_b:
        raise ValueError("Hashes must be non-empty hex strings.")
    if len(hex_a) != len(hex_b):
        raise ValueError(f"Hash length mismatch: {len(hex_a)} vs {len(hex_b)}")
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def _load_verification_grid(image_path: Path, grid_size: int = 512) -> np.ndarray:
    gray = _load_gray_array(image_path).astype(np.float32)
    return cv2.resize(gray, (grid_size, grid_size), interpolation=cv2.INTER_AREA)


def compute_local_block_similarity(
    image_a: str | Path,
    image_b: str | Path,
    *,
    grid_size: int = 512,
    blocks_per_axis: int = 8,
    min_block_std: float = 8.0,
) -> tuple[float, float, int]:
    """
    Compare two images across an 8x8 grid of 64x64 blocks to verify local content identity.

    Distinct students' marksheets on the same template correlate globally (~0.98) on borders,
    but diverge sharply (min_block_ncc <= ~0.60) in text/marks blocks.
    Returns (min_block_ncc, mean_block_ncc, active_blocks).
    """
    arr_a = _load_verification_grid(Path(image_a), grid_size=grid_size)
    arr_b = _load_verification_grid(Path(image_b), grid_size=grid_size)
    step = grid_size // blocks_per_axis
    corrs: list[float] = []

    for r in range(blocks_per_axis):
        for c in range(blocks_per_axis):
            pa = arr_a[r * step : (r + 1) * step, c * step : (c + 1) * step]
            pb = arr_b[r * step : (r + 1) * step, c * step : (c + 1) * step]
            std_a = float(pa.std())
            std_b = float(pb.std())
            if std_a > min_block_std and std_b > min_block_std:
                na = (pa - float(pa.mean())) / (std_a + 1e-6)
                nb = (pb - float(pb.mean())) / (std_b + 1e-6)
                corrs.append(float(np.mean(na * nb)))
            elif abs(float(pa.std()) - float(pb.std())) > 15.0:
                corrs.append(0.0)

    if not corrs:
        # Uniform blank images fallback to whole-image normalized correlation.
        na = (arr_a - float(arr_a.mean())) / (float(arr_a.std()) + 1e-6)
        nb = (arr_b - float(arr_b.mean())) / (float(arr_b.std()) + 1e-6)
        whole = float(np.mean(na * nb))
        return whole, whole, 0

    return float(min(corrs)), float(np.mean(corrs)), len(corrs)


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _resolve_raster_path(row: pd.Series, root_dir: Path) -> Path | None:
    for col in ("rendered_path", "file_relpath"):
        val = row.get(col)
        if isinstance(val, str) and val.strip():
            candidate = Path(val.strip())
            resolved = candidate if candidate.is_absolute() else root_dir / candidate
            if resolved.is_file() and resolved.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                return resolved
    return None


def _member_fingerprint(row: pd.Series, idx: int) -> str:
    for col in ("sha256", "pixel_sha256", "image_id", "file_relpath"):
        val = str(row.get(col, "") or "").strip()
        if val:
            return f"{col}:{val}"
    return f"row:{idx}"


def _deterministic_cluster_id(work: pd.DataFrame, members: list[int]) -> str:
    tokens = sorted(_member_fingerprint(work.loc[i], i) for i in members)
    digest = hashlib.sha256("|".join(tokens).encode("utf-8")).hexdigest()[:12]
    return f"DUP_{digest}"


def detect_duplicates(
    df: pd.DataFrame,
    *,
    root_dir: str | Path = ROOT,
    phash_max_distance: int = DEFAULT_PHASH_MAX_DISTANCE,
    dhash_max_distance: int = DEFAULT_DHASH_MAX_DISTANCE,
    review_phash_max_distance: int = DEFAULT_REVIEW_PHASH_MAX_DISTANCE,
    review_dhash_max_distance: int = DEFAULT_REVIEW_DHASH_MAX_DISTANCE,
    verify_min_block_ncc: float = DEFAULT_VERIFY_MIN_BLOCK_NCC,
    verify_mean_block_ncc: float = DEFAULT_VERIFY_MEAN_BLOCK_NCC,
    recompute_missing_hashes: bool = True,
    preserve_existing_clusters: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Conservative duplicate detection returning `(updated_df, confirmed_clusters_df, review_candidates_df)`.

    Confirmed duplicate edges (merged via `duplicate_cluster_id`):
      - `exact_sha256`: identical file bytes
      - `pixel_sha256`: identical normalized RGB pixel arrays
      - `verified_near_duplicate`: `(phash <= phash_max_distance AND dhash <= dhash_max_distance)`
        AND local 8x8 block similarity passes (`min_block_ncc >= verify_min_block_ncc` and
        `mean_block_ncc >= verify_mean_block_ncc`).

    Uncertain perceptual matches (e.g., weak dHash/pHash matches failing block verification
    or broader review-band matches) are recorded ONLY in `review_candidates_df` and flagged
    with `duplicate_status = "manual_review"` without merging splits or transitive chaining.
    """
    confirmed_cols = ["duplicate_cluster_id", "cluster_size", "match_reasons", "image_ids", "document_groups"]
    review_cols = [
        "image_id_a",
        "image_id_b",
        "phash_distance",
        "dhash_distance",
        "min_block_ncc",
        "mean_block_ncc",
        "review_reason",
    ]

    if df.empty:
        updated = df.copy()
        for col in ("duplicate_cluster_id", "duplicate_status"):
            if col not in updated.columns:
                updated[col] = pd.Series(dtype=str)
        return (
            updated,
            pd.DataFrame(columns=confirmed_cols),
            pd.DataFrame(columns=review_cols),
        )

    work = normalize_metadata_dataframe(df).reset_index(drop=True)
    root_path = Path(root_dir)

    for col in ("sha256", "pixel_sha256", "phash", "dhash", "duplicate_cluster_id", "duplicate_status"):
        if col not in work.columns:
            work[col] = ""
        work[col] = work[col].fillna("").astype(str).str.strip()

    existing_non_empty = work["duplicate_cluster_id"] != ""
    if preserve_existing_clusters and existing_non_empty.all():
        # Preserve existing cluster assignments without silently overwriting or splitting them.
        summary_rows = []
        for cid, grp in work.groupby("duplicate_cluster_id", sort=True):
            if len(grp) > 1:
                summary_rows.append(
                    {
                        "duplicate_cluster_id": cid,
                        "cluster_size": int(len(grp)),
                        "match_reasons": "preserved_existing",
                        "image_ids": "|".join(str(x) for x in grp["image_id"]) if "image_id" in grp.columns else "",
                        "document_groups": "|".join(sorted({str(x) for x in grp["document_group_id"]}))
                        if "document_group_id" in grp.columns
                        else "",
                    }
                )
        return (
            work,
            pd.DataFrame(summary_rows, columns=confirmed_cols),
            pd.DataFrame(columns=review_cols),
        )

    if preserve_existing_clusters and existing_non_empty.any():
        raise ValueError(
            "Partial existing 'duplicate_cluster_id' assignments detected. Pass "
            "preserve_existing_clusters=False to recompute clusters explicitly without silently overwriting."
        )

    raster_paths: list[Path | None] = [_resolve_raster_path(row, root_path) for _, row in work.iterrows()]

    if recompute_missing_hashes:
        for idx, row in work.iterrows():
            rel = str(row.get("file_relpath", "") or "").strip()
            if not row["sha256"] and rel:
                src_path = Path(rel) if Path(rel).is_absolute() else root_path / rel
                if src_path.is_file():
                    work.at[idx, "sha256"] = compute_sha256(src_path)
            raster_path = raster_paths[idx]
            if raster_path is not None:
                if not row["pixel_sha256"]:
                    work.at[idx, "pixel_sha256"] = compute_pixel_sha256(raster_path)
                if not row["phash"]:
                    work.at[idx, "phash"] = compute_phash(raster_path)
                if not row["dhash"]:
                    work.at[idx, "dhash"] = compute_dhash(raster_path)

    n = len(work)
    uf = _UnionFind(n)
    confirmed_reasons: dict[tuple[int, int], set[str]] = {}
    review_rows: list[dict[str, object]] = []
    manual_review_indices: set[int] = set()

    def link_confirmed(i: int, j: int, reason: str) -> None:
        uf.union(i, j)
        key = (min(i, j), max(i, j))
        confirmed_reasons.setdefault(key, set()).add(reason)

    # 1. Exact byte duplicates (SHA-256)
    by_sha: dict[str, list[int]] = {}
    for idx, val in enumerate(work["sha256"]):
        if val:
            by_sha.setdefault(val, []).append(idx)
    for indices in by_sha.values():
        for other in indices[1:]:
            link_confirmed(indices[0], other, "exact_sha256")

    # 2. Exact decoded pixel duplicates (pixel_sha256)
    by_px: dict[str, list[int]] = {}
    for idx, val in enumerate(work["pixel_sha256"]):
        if val:
            by_px.setdefault(val, []).append(idx)
    for indices in by_px.values():
        for other in indices[1:]:
            link_confirmed(indices[0], other, "pixel_sha256")

    # 3. Conservative candidate perceptual verification (no OR chaining; strong block confirmation required)
    phashes = work["phash"].tolist()
    dhashes = work["dhash"].tolist()
    img_ids = work["image_id"].astype(str).tolist() if "image_id" in work.columns else [str(k) for k in range(n)]

    for i in range(n):
        pi, di = phashes[i], dhashes[i]
        for j in range(i + 1, n):
            if uf.find(i) == uf.find(j):
                continue
            pj, dj = phashes[j], dhashes[j]
            if not (pi and pj and di and dj):
                continue

            p_dist = hamming_distance(pi, pj)
            d_dist = hamming_distance(di, dj)

            if p_dist <= phash_max_distance and d_dist <= dhash_max_distance:
                rp_a, rp_b = raster_paths[i], raster_paths[j]
                if rp_a is not None and rp_b is not None:
                    min_ncc, mean_ncc, _ = compute_local_block_similarity(rp_a, rp_b)
                    if min_ncc >= verify_min_block_ncc and mean_ncc >= verify_mean_block_ncc:
                        link_confirmed(i, j, "verified_near_duplicate")
                    else:
                        manual_review_indices.update((i, j))
                        review_rows.append(
                            {
                                "image_id_a": img_ids[i],
                                "image_id_b": img_ids[j],
                                "phash_distance": int(p_dist),
                                "dhash_distance": int(d_dist),
                                "min_block_ncc": round(min_ncc, 4),
                                "mean_block_ncc": round(mean_ncc, 4),
                                "review_reason": "perceptual_match_failed_block_verification",
                            }
                        )
                else:
                    # Without both rasters available for verification, do not auto-merge.
                    manual_review_indices.update((i, j))
                    review_rows.append(
                        {
                            "image_id_a": img_ids[i],
                            "image_id_b": img_ids[j],
                            "phash_distance": int(p_dist),
                            "dhash_distance": int(d_dist),
                            "min_block_ncc": None,
                            "mean_block_ncc": None,
                            "review_reason": "perceptual_candidate_unverified_missing_raster",
                        }
                    )
            elif (
                (p_dist <= phash_max_distance or d_dist <= dhash_max_distance)
                and p_dist <= review_phash_max_distance
                and d_dist <= review_dhash_max_distance
            ):
                manual_review_indices.update((i, j))
                review_rows.append(
                    {
                        "image_id_a": img_ids[i],
                        "image_id_b": img_ids[j],
                        "phash_distance": int(p_dist),
                        "dhash_distance": int(d_dist),
                        "min_block_ncc": None,
                        "mean_block_ncc": None,
                        "review_reason": "weak_single_hash_candidate_manual_review",
                    }
                )

    components: dict[int, list[int]] = {}
    for idx in range(n):
        components.setdefault(uf.find(idx), []).append(idx)

    cluster_ids = [""] * n
    statuses = ["unique"] * n
    summary_rows = []

    for members in components.values():
        cid = _deterministic_cluster_id(work, members)
        is_confirmed_dup = len(members) > 1
        for idx in members:
            cluster_ids[idx] = cid
            if is_confirmed_dup:
                statuses[idx] = "confirmed_duplicate"
            elif idx in manual_review_indices:
                statuses[idx] = "manual_review"

        if is_confirmed_dup:
            edge_reasons: set[str] = set()
            member_set = set(members)
            for (i, j), edge_r in confirmed_reasons.items():
                if i in member_set and j in member_set:
                    edge_reasons.update(edge_r)
            summary_rows.append(
                {
                    "duplicate_cluster_id": cid,
                    "cluster_size": len(members),
                    "match_reasons": "|".join(sorted(edge_reasons)),
                    "image_ids": "|".join(sorted(img_ids[i] for i in members)),
                    "document_groups": "|".join(
                        sorted({str(work.at[i, "document_group_id"]) for i in members})
                    )
                    if "document_group_id" in work.columns
                    else "",
                }
            )

    summary_rows.sort(key=lambda r: str(r["duplicate_cluster_id"]))
    work["duplicate_cluster_id"] = cluster_ids
    work["duplicate_status"] = statuses

    confirmed_df = pd.DataFrame(summary_rows, columns=confirmed_cols)
    review_df = pd.DataFrame(review_rows, columns=review_cols)
    return work, confirmed_df, review_df


def assign_duplicate_clusters(
    df: pd.DataFrame,
    *,
    root_dir: str | Path = ROOT,
    phash_max_distance: int = DEFAULT_PHASH_MAX_DISTANCE,
    dhash_max_distance: int = DEFAULT_DHASH_MAX_DISTANCE,
    recompute_missing_hashes: bool = True,
    preserve_existing_clusters: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Backward-compatible wrapper returning `(updated_df, confirmed_clusters_df)` with
    `manual_review_candidates` attached in `confirmed_clusters_df.attrs`.
    """
    updated, confirmed_df, review_df = detect_duplicates(
        df,
        root_dir=root_dir,
        phash_max_distance=phash_max_distance,
        dhash_max_distance=dhash_max_distance,
        recompute_missing_hashes=recompute_missing_hashes,
        preserve_existing_clusters=preserve_existing_clusters,
    )
    confirmed_df.attrs["manual_review_candidates"] = review_df
    return updated, confirmed_df

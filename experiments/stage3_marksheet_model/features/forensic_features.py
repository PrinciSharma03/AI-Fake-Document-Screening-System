"""Layout-agnostic marksheet forensic feature extraction (Stage 3 v2).

Captures 88 scale- and template-invariant forensic features across six families without
any hardcoded template coordinates:
1. Global image quality & capture statistics (7 features)
2. Fine multi-scale JPEG Error Level Analysis (ELA) spatial & neighbor-step outliers (18 features)
3. Fine 24x24 patch paper-noise, smooth-illumination step, and neighbor jumps (18 features)
4. Dimensionless OCR token-level ink sharpness & numeric-only self-normalized checks (14 features)
5. Expanded padded-box vs outer-paper-ring forensics & row alignment residuals (25 features)
6. JPEG 8x8 block-grid phase shift & high-frequency spectral anomalies (6 features)
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from experiments.stage3_marksheet_model.preprocessing.normalize import (
    extract_dynamic_text_boxes,
    load_normalized_rgb_and_gray,
)


FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "global": (
        "blur_laplacian_var",
        "noise_gaussian_std",
        "noise_hf_mad",
        "edge_density",
        "contrast_std",
        "ocr_mean_conf",
        "ocr_word_count",
    ),
    "ela": (
        "ela90_b32_max_over_med",
        "ela90_b32_p99_over_med",
        "ela90_b32_max_z",
        "ela90_b32_min_z",
        "ela90_b32_outlier_frac_z3",
        "ela90_b24_max_z",
        "ela90_b24_p995_z",
        "ela90_b24_neighbor_max_z",
        "ela90_b24_neighbor_p99_z",
        "ela90_chroma_b24_max_z",
        "ela90_chroma_b24_p99_over_med",
        "ela75_b32_max_z",
        "ela75_b24_max_z",
        "ela75_b24_neighbor_max_z",
        "ela16_b_max_z",
        "ela16_b_min_z",
        "ela16_outlier_frac_z3",
        "ela24_top5_compactness",
    ),
    "patch_grid": (
        "p24_paper_noise_max_pos_z",
        "p24_paper_noise_min_neg_z",
        "p24_paper_noise_max_abs_z",
        "p24_paper_noise_nbr_max_z",
        "p24_paper_noise_outlier_frac",
        "p24_paper_illum_max_abs_z",
        "p24_paper_illum_nbr_max_z",
        "p24_paper_illum_p99_abs_z",
        "p24_chroma_resid_max_abs_z",
        "p24_chroma_resid_nbr_max_z",
        "p24_chroma_resid_p99_abs_z",
        "p24_ink_sharp_norm_max_z",
        "p24_ink_sharp_norm_min_z",
        "p24_ink_sharp_norm_iqr",
        "p24_paper_grad_max_z",
        "p24_paper_grad_nbr_max_z",
        "p24_noise_top5_compactness",
        "p24_noise_l1_asym",
    ),
    "ocr_numeric_tokens": (
        "num_tok_ink_sharp_max_abs_z",
        "num_tok_ink_sharp_min_z",
        "num_tok_ink_sharp_max_z",
        "num_tok_paper_noise_max_abs_z",
        "num_tok_paper_noise_min_z",
        "num_tok_paper_noise_max_z",
        "num_tok_ela_max_z",
        "num_tok_ela_max_abs",
        "num_tok_bg_delta_max",
        "num_tok_bg_delta_max_z",
        "num_tok_chroma_delta_max",
        "num_tok_chroma_delta_max_z",
        "num_tok_ink_contrast_max_abs_z",
        "all_tok_ink_sharp_max_abs_z",
        "col_tok_sharp_max_abs_z",
        "col_tok_bg_max_abs_z",
        "col_tok_chroma_max_abs_z",
        "col_tok_noise_max_abs_z",
        "col_tok_ela90_max_abs_z",
        "col_tok_ela95_max_abs_z",
        "col_tok_ink_dark_max_abs_z",
        "col_tok_x0_align_max_dev",
        "num_tok_log_sharp_max_abs_z",
        "num_tok_log_sharp_min_z",
        "num_tok_log_sharp_max_z",
        "num_tok_grad_ratio_max_abs_z",
        "num_tok_grad_ratio_min_z",
        "col_tok_log_sharp_max_abs_z",
        "col_tok_grad_ratio_max_abs_z",
        "subpix_row_cy_resid_max",
    ),
    "ring_and_alignment": (
        "ring_bg_delta_max",
        "ring_bg_delta_max_z",
        "ring_bg_delta_p95",
        "ring_chroma_delta_max",
        "ring_chroma_delta_max_z",
        "ring_paper_noise_ratio_max",
        "ring_paper_noise_delta_max_abs_z",
        "ring_paper_noise_min_z",
        "ring_ela90_delta_max",
        "ring_ela90_delta_max_z",
        "ring_ela75_delta_max_z",
        "ring_seam_grad_max",
        "ring_seam_grad_max_z",
        "num_ring_bg_delta_max",
        "num_ring_bg_delta_max_z",
        "num_ring_chroma_delta_max",
        "num_ring_chroma_delta_max_z",
        "num_ring_noise_ratio_max",
        "num_ring_noise_delta_max_abs_z",
        "num_ring_ela90_max_z",
        "num_ring_seam_grad_max_z",
        "row_cy_resid_max",
        "row_cy_resid_p95",
        "row_h_ratio_dev_max",
        "row_h_ratio_dev_p95",
    ),
    "frequency_jpeg": (
        "jpeg_grid_blockiness_ratio",
        "jpeg_grid_tile_var",
        "jpeg_grid_max_tile_z",
        "jpeg_grid_min_tile_z",
        "fft_hf_energy_ratio",
        "fft_hf_tile_max_z",
    ),
}

ALL_STAGE3_FEATURES: tuple[str, ...] = tuple(
    feat for cols in FEATURE_GROUPS.values() for feat in cols
)


def _robust_z_scores(values: np.ndarray, floor_scale: float = 1e-4) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med))) * 1.4826
    scale = max(mad, floor_scale)
    return (arr - med) / scale


def _compactness_of_top_k(coords: list[tuple[float, float]], scores: np.ndarray, k: int, diag: float) -> float:
    if len(coords) < 2 or diag <= 1.0:
        return 1.0
    k_eff = min(k, len(coords))
    top_idx = np.argsort(scores)[-k_eff:]
    pts = np.asarray([coords[int(i)] for i in top_idx], dtype=np.float64)
    dists: list[float] = []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            dists.append(float(np.linalg.norm(pts[i] - pts[j])))
    return float(np.mean(dists) / diag) if dists else 1.0


def _jpeg_ela_maps(bgr: np.ndarray, quality: int) -> tuple[np.ndarray, np.ndarray]:
    ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError(f"Failed JPEG encode for ELA at quality {quality}")
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    if dec is None:
        raise RuntimeError(f"Failed JPEG decode for ELA at quality {quality}")
    ycrcb_orig = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    ycrcb_rec = cv2.cvtColor(dec, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    diff = np.abs(ycrcb_orig - ycrcb_rec)
    return diff[:, :, 0], 0.5 * (diff[:, :, 1] + diff[:, :, 2])


def _grid_block_means(map2d: np.ndarray, block: int, trim_frac: float = 0.03) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]:
    """Compute non-overlapping block averages reshaped as 2D grid + flat array + centers."""
    h, w = map2d.shape[:2]
    my, mx = int(h * trim_frac), int(w * trim_frac)
    sub = map2d[my : h - my, mx : w - mx]
    sh, sw = sub.shape[:2]
    rows = sh // block
    cols = sw // block
    if rows < 2 or cols < 2:
        val = float(np.mean(sub))
        return np.array([[val]]), np.array([val]), [(w / 2.0, h / 2.0)]
    cropped = sub[: rows * block, : cols * block]
    grid = cropped.reshape(rows, block, cols, block).mean(axis=(1, 3))
    coords = [
        (float(mx + (c + 0.5) * block), float(my + (r + 0.5) * block))
        for r in range(rows)
        for c in range(cols)
    ]
    return grid.astype(np.float64), grid.ravel().astype(np.float64), coords


def _neighbor_jump_max(grid: np.ndarray, floor_scale: float) -> tuple[float, float]:
    """Measure max and p99 robust z-score of 4-neighbor differences on a 2D block grid."""
    if grid.shape[0] < 2 or grid.shape[1] < 2:
        return 0.0, 0.0
    nbr_diffs = np.zeros_like(grid, dtype=np.float64)
    count = np.zeros_like(grid, dtype=np.float64)
    dh = np.abs(grid[:, 1:] - grid[:, :-1])
    dv = np.abs(grid[1:, :] - grid[:-1, :])
    nbr_diffs[:, 1:] += dh
    nbr_diffs[:, :-1] += dh
    count[:, 1:] += 1.0
    count[:, :-1] += 1.0
    nbr_diffs[1:, :] += dv
    nbr_diffs[:-1, :] += dv
    count[1:, :] += 1.0
    count[:-1, :] += 1.0
    mean_jump = nbr_diffs / np.maximum(count, 1.0)
    z = _robust_z_scores(mean_jump.ravel(), floor_scale=floor_scale)
    return float(np.max(z)), float(np.percentile(z, 99))


def extract_stage3_forensic_features(image_path: str | Path) -> dict[str, float]:
    """Extract all 88 layout-agnostic marksheet forensic features cleanly and deterministically."""
    rgb, gray = load_normalized_rgb_and_gray(image_path, target_width=1000)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = gray.shape[:2]
    diag = math.hypot(h, w)

    gray_f = gray.astype(np.float32)
    lap_map = cv2.Laplacian(gray, cv2.CV_32F)
    blur_gauss5 = cv2.GaussianBlur(gray_f, (5, 5), 0)
    med3 = cv2.medianBlur(gray, 3).astype(np.float32)
    hf_resid = gray_f - med3
    gauss_resid = gray_f - blur_gauss5

    sobel_x = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(sobel_x * sobel_x + sobel_y * sobel_y)
    edges = cv2.Canny(gray, 100, 200)

    smooth_y = cv2.GaussianBlur(gray_f, (121, 121), 0)
    paper_illum_resid = gray_f - smooth_y
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    cr_resid = ycrcb[:, :, 1] - cv2.GaussianBlur(ycrcb[:, :, 1], (121, 121), 0)
    cb_resid = ycrcb[:, :, 2] - cv2.GaussianBlur(ycrcb[:, :, 2], (121, 121), 0)
    chroma_resid_mag = np.sqrt(cr_resid * cr_resid + cb_resid * cb_resid)

    ela90_y, ela90_c = _jpeg_ela_maps(bgr, 90)
    ela75_y, _ = _jpeg_ela_maps(bgr, 75)
    ela95_y, _ = _jpeg_ela_maps(bgr, 95)

    tokens, ocr_mean_conf = extract_dynamic_text_boxes(gray, min_conf=25.0)
    dil_k7 = np.ones((7, 7), dtype=np.uint8)

    # 1. Global (7)
    hf_abs = np.abs(hf_resid)
    hf_med = float(np.median(hf_abs))
    hf_mad = float(np.median(np.abs(hf_abs - hf_med))) * 1.4826

    feats: dict[str, float] = {
        "blur_laplacian_var": float(np.var(lap_map)),
        "noise_gaussian_std": float(np.std(gauss_resid)),
        "noise_hf_mad": hf_mad,
        "edge_density": float(np.count_nonzero(edges) / max(1, edges.size)),
        "contrast_std": float(np.std(gray_f)),
        "ocr_mean_conf": float(ocr_mean_conf),
        "ocr_word_count": float(len(tokens)),
    }

    # 2. Multi-scale ELA with neighbor jumps (18)
    _, b32, _ = _grid_block_means(ela90_y, 32)
    g24, b24, coords24 = _grid_block_means(ela90_y, 24)
    _, c24, _ = _grid_block_means(ela90_c, 24)
    _, b75_32, _ = _grid_block_means(ela75_y, 32)
    g75_24, b75_24, _ = _grid_block_means(ela75_y, 24)
    _, b16, _ = _grid_block_means(ela90_y, 16)

    b32_med = max(float(np.median(b32)), 0.05)
    b32_z = _robust_z_scores(b32, floor_scale=0.04)
    b24_z = _robust_z_scores(b24, floor_scale=0.05)
    c24_z = _robust_z_scores(c24, floor_scale=0.03)
    b75_32_z = _robust_z_scores(b75_32, floor_scale=0.05)
    b75_24_z = _robust_z_scores(b75_24, floor_scale=0.05)
    b16_z = _robust_z_scores(b16, floor_scale=0.06)

    ela24_nbr_max, ela24_nbr_p99 = _neighbor_jump_max(g24, floor_scale=0.04)
    ela75_nbr_max, _ = _neighbor_jump_max(g75_24, floor_scale=0.05)

    feats.update(
        {
            "ela90_b32_max_over_med": float(np.max(b32) / b32_med),
            "ela90_b32_p99_over_med": float(np.percentile(b32, 99) / b32_med),
            "ela90_b32_max_z": float(np.max(b32_z)),
            "ela90_b32_min_z": float(np.min(b32_z)),
            "ela90_b32_outlier_frac_z3": float(np.mean(np.abs(b32_z) > 3.0)),
            "ela90_b24_max_z": float(np.max(b24_z)),
            "ela90_b24_p995_z": float(np.percentile(b24_z, 99.5)),
            "ela90_b24_neighbor_max_z": ela24_nbr_max,
            "ela90_b24_neighbor_p99_z": ela24_nbr_p99,
            "ela90_chroma_b24_max_z": float(np.max(c24_z)),
            "ela90_chroma_b24_p99_over_med": float(np.percentile(c24, 99) / max(float(np.median(c24)), 0.03)),
            "ela75_b32_max_z": float(np.max(b75_32_z)),
            "ela75_b24_max_z": float(np.max(b75_24_z)),
            "ela75_b24_neighbor_max_z": ela75_nbr_max,
            "ela16_b_max_z": float(np.max(b16_z)),
            "ela16_b_min_z": float(np.min(b16_z)),
            "ela16_outlier_frac_z3": float(np.mean(np.abs(b16_z) > 3.0)),
            "ela24_top5_compactness": _compactness_of_top_k(coords24, np.abs(b24_z), 5, diag),
        }
    )

    # 3. Fine 24x24 patch grid with 2D neighbor jumps (18)
    my, mx = int(h * 0.05), int(w * 0.05)
    patch_sz = 24
    sub_h = ((h - 2 * my) // patch_sz) * patch_sz
    sub_w = ((w - 2 * mx) // patch_sz) * patch_sz
    rows_g = max(2, sub_h // patch_sz)
    cols_g = max(2, sub_w // patch_sz)

    p_pn_grid = np.zeros((rows_g, cols_g), dtype=np.float64)
    p_ir_grid = np.zeros((rows_g, cols_g), dtype=np.float64)
    p_cr_grid = np.zeros((rows_g, cols_g), dtype=np.float64)
    p_gr_grid = np.zeros((rows_g, cols_g), dtype=np.float64)
    p_sharp_list: list[float] = []
    p_coords: list[tuple[float, float]] = []

    global_paper_cut = float(np.percentile(gray_f[my : my + sub_h, mx : mx + sub_w], 50))
    for r in range(rows_g):
        y0 = my + r * patch_sz
        for c in range(cols_g):
            x0 = mx + c * patch_sz
            pg = gray_f[y0 : y0 + patch_sz, x0 : x0 + patch_sz]
            phf = hf_resid[y0 : y0 + patch_sz, x0 : x0 + patch_sz]
            pgm = grad_mag[y0 : y0 + patch_sz, x0 : x0 + patch_sz]
            plap = lap_map[y0 : y0 + patch_sz, x0 : x0 + patch_sz]
            pir = paper_illum_resid[y0 : y0 + patch_sz, x0 : x0 + patch_sz]
            pcr = chroma_resid_mag[y0 : y0 + patch_sz, x0 : x0 + patch_sz]
            ped = edges[y0 : y0 + patch_sz, x0 : x0 + patch_sz]

            pmask = (pg >= global_paper_cut) & (pgm < 25.0)
            if int(np.count_nonzero(pmask)) >= 32:
                p_pn_grid[r, c] = float(np.std(phf[pmask]))
                p_ir_grid[r, c] = float(np.mean(pir[pmask]))
                p_cr_grid[r, c] = float(np.mean(pcr[pmask]))
                p_gr_grid[r, c] = float(np.max(pgm[pmask]))
            else:
                p_pn_grid[r, c] = float(np.std(phf))
                p_ir_grid[r, c] = float(np.mean(pir))
                p_cr_grid[r, c] = float(np.mean(pcr))
                p_gr_grid[r, c] = float(np.mean(pgm))

            edge_cnt = int(np.count_nonzero(ped))
            if edge_cnt >= 16:
                # Dimensionless edge-normalized ink sharpness (invariant to digit/word density!)
                p_sharp_list.append(float(np.mean(np.abs(plap[ped > 0]))))

            p_coords.append((float(x0 + patch_sz / 2), float(y0 + patch_sz / 2)))

    ppn_flat = p_pn_grid.ravel()
    pir_flat = p_ir_grid.ravel()
    pcr_flat = p_cr_grid.ravel()
    pgr_flat = p_gr_grid.ravel()
    psharp_arr = np.asarray(p_sharp_list if p_sharp_list else [float(np.mean(np.abs(lap_map)))], dtype=np.float64)

    ppn_z = _robust_z_scores(ppn_flat, floor_scale=0.12)
    pir_z = _robust_z_scores(pir_flat, floor_scale=0.50)
    pcr_z = _robust_z_scores(pcr_flat, floor_scale=0.25)
    psharp_z = _robust_z_scores(psharp_arr, floor_scale=1.5)
    pgr_z = _robust_z_scores(pgr_flat, floor_scale=0.45)

    ppn_nbr_max, _ = _neighbor_jump_max(p_pn_grid, floor_scale=0.12)
    pir_nbr_max, _ = _neighbor_jump_max(p_ir_grid, floor_scale=0.45)
    pcr_nbr_max, _ = _neighbor_jump_max(p_cr_grid, floor_scale=0.25)
    pgr_nbr_max, _ = _neighbor_jump_max(p_gr_grid, floor_scale=0.45)

    sq75, sq25 = np.percentile(psharp_arr, [75, 25])
    feats.update(
        {
            "p24_paper_noise_max_pos_z": float(np.max(ppn_z)),
            "p24_paper_noise_min_neg_z": float(np.min(ppn_z)),
            "p24_paper_noise_max_abs_z": float(np.max(np.abs(ppn_z))),
            "p24_paper_noise_nbr_max_z": ppn_nbr_max,
            "p24_paper_noise_outlier_frac": float(np.mean(np.abs(ppn_z) > 3.0)),
            "p24_paper_illum_max_abs_z": float(np.max(np.abs(pir_z))),
            "p24_paper_illum_nbr_max_z": pir_nbr_max,
            "p24_paper_illum_p99_abs_z": float(np.percentile(np.abs(pir_z), 99)),
            "p24_chroma_resid_max_abs_z": float(np.max(np.abs(pcr_z))),
            "p24_chroma_resid_nbr_max_z": pcr_nbr_max,
            "p24_chroma_resid_p99_abs_z": float(np.percentile(np.abs(pcr_z), 99)),
            "p24_ink_sharp_norm_max_z": float(np.max(psharp_z)),
            "p24_ink_sharp_norm_min_z": float(np.min(psharp_z)),
            "p24_ink_sharp_norm_iqr": float((sq75 - sq25) / max(float(np.median(psharp_arr)), 1.0)),
            "p24_paper_grad_max_z": float(np.max(pgr_z)),
            "p24_paper_grad_nbr_max_z": pgr_nbr_max,
            "p24_noise_top5_compactness": _compactness_of_top_k(p_coords, np.abs(ppn_z), 5, diag),
            "p24_noise_l1_asym": float(abs(float(np.max(ppn_z))) + abs(float(np.min(ppn_z)))),
        }
    )

    # 4 & 5. Dynamic OCR token + padded-box vs outer paper ring + row alignment
    t_ink_sharp: list[float] = []
    t_log_sharp: list[float] = []
    t_grad_ratio: list[float] = []
    t_paper_noise: list[float] = []
    t_ela90: list[float] = []
    t_bg_delta: list[float] = []
    t_chroma_delta: list[float] = []
    t_ink_contrast: list[float] = []
    t_is_num: list[bool] = []

    r_bg_delta: list[float] = []
    r_ch_delta: list[float] = []
    r_noise_ratio: list[float] = []
    r_noise_delta: list[float] = []
    r_ela90_delta: list[float] = []
    r_ela75_delta: list[float] = []
    r_seam_grad: list[float] = []
    r_is_num: list[bool] = []

    valid_tok_geoms: list[tuple[float, float]] = []  # (cy, bh)
    subpix_geoms: list[tuple[float, float]] = []  # (ink_weighted_cy, bh)
    col_records: list[dict[str, float]] = []

    for tok in tokens:
        x0, y0, x1, y1 = tok["box"]
        bh_tok = y1 - y0
        bw_tok = x1 - x0
        cy_tok = 0.5 * (y0 + y1)
        valid_tok_geoms.append((cy_tok, float(bh_tok)))
        in_table_body = (0.20 * h <= cy_tok <= 0.87 * h) and (bw_tok <= int(0.26 * w))

        # Tight box vs immediate 8px band
        p1 = 8
        ex0, ey0 = max(0, x0 - p1), max(0, y0 - p1)
        ex1, ey1 = min(w, x1 + p1), min(h, y1 + p1)
        if ex1 - ex0 <= bw_tok + 2 or ey1 - ey0 <= bh_tok + 2:
            continue

        b_g = gray_f[y0:y1, x0:x1]
        b_hf = hf_resid[y0:y1, x0:x1]
        b_gm = grad_mag[y0:y1, x0:x1]
        b_lap = lap_map[y0:y1, x0:x1]
        b_ed = edges[y0:y1, x0:x1]
        b_ela = ela90_y[y0:y1, x0:x1]
        b_yc = ycrcb[y0:y1, x0:x1]

        s_mask = np.ones((ey1 - ey0, ex1 - ex0), dtype=bool)
        s_mask[y0 - ey0 : y1 - ey0, x0 - ex0 : x1 - ex0] = False
        s_g = gray_f[ey0:ey1, ex0:ex1][s_mask]
        s_gm = grad_mag[ey0:ey1, ex0:ex1][s_mask]
        s_cr = ycrcb[ey0:ey1, ex0:ex1, 1][s_mask]
        s_cb = ycrcb[ey0:ey1, ex0:ex1, 2][s_mask]

        s_pmask = (s_g >= float(np.percentile(s_g, 55))) & (s_gm < 25.0)
        if not s_pmask.any():
            s_pmask = s_g >= float(np.percentile(s_g, 55))
        s_bg = float(np.median(s_g[s_pmask]))
        s_crm = float(np.median(s_cr[s_pmask]))
        s_cbm = float(np.median(s_cb[s_pmask]))

        # Dilate ink mask 7x7 inside box so paper-noise & background avoid JPEG ringing halo
        b_ink_raw = (b_ed > 0) | (b_g < float(np.percentile(b_g, 25)))
        b_excl = cv2.dilate(b_ink_raw.astype(np.uint8), dil_k7) > 0
        b_pmask = (~b_excl) & (b_g >= float(np.percentile(b_g, 55)))
        if int(np.count_nonzero(b_pmask)) < 16:
            b_pmask = (b_g >= float(np.percentile(b_g, 60))) & (b_gm < 25.0)
        b_bg = float(np.median(b_g[b_pmask])) if b_pmask.any() else float(np.median(b_g))
        b_crm = float(np.median(b_yc[:, :, 1][b_pmask])) if b_pmask.any() else float(np.median(b_yc[:, :, 1]))
        b_cbm = float(np.median(b_yc[:, :, 2][b_pmask])) if b_pmask.any() else float(np.median(b_yc[:, :, 2]))
        b_pn = float(np.std(b_hf[b_pmask])) if int(np.count_nonzero(b_pmask)) >= 12 else float(np.std(b_hf))

        ink_mask = (b_ed > 0) | (b_g < float(np.percentile(b_g, 20)))
        ink_sharp = float(np.mean(np.abs(b_lap[ink_mask]))) if ink_mask.any() else float(np.mean(np.abs(b_lap)))
        b_ink_dark = float(np.percentile(b_g, 5))
        b_paper_p85 = float(np.percentile(b_g, 85))
        b_ink_w = np.clip(b_paper_p85 - b_g, 0.0, None)
        b_wsum = float(np.sum(b_ink_w))
        if b_wsum > 1e-3:
            yy_box = np.arange(y0, y1, dtype=np.float64)[:, None]
            subpix_cy = float(np.sum(yy_box * b_ink_w) / b_wsum)
        else:
            subpix_cy = cy_tok
        subpix_geoms.append((subpix_cy, float(bh_tok)))

        log_sharp = float(math.log1p(max(0.0, ink_sharp)))
        eb_mask = ink_mask
        grad_p90 = float(np.percentile(b_gm[eb_mask], 90)) if eb_mask.any() else float(np.percentile(b_gm, 90))
        grad_ratio = grad_p90 / max(b_paper_p85 - b_ink_dark, 10.0)

        t_ink_sharp.append(ink_sharp)
        t_log_sharp.append(log_sharp)
        t_grad_ratio.append(grad_ratio)
        t_paper_noise.append(b_pn)
        t_ela90.append(float(np.mean(b_ela)))
        t_bg_delta.append(abs(b_bg - s_bg))
        t_chroma_delta.append(math.hypot(b_crm - s_crm, b_cbm - s_cbm))
        t_ink_contrast.append(s_bg - b_ink_dark)
        t_is_num.append(bool(tok["is_numeric"]) and in_table_body)

        # Cell crop extending rightwards up to +32px to capture clean paper inside table cell
        if in_table_body and tok["is_numeric"]:
            cx0, cy0 = max(2, x0 - 6), max(2, y0 - 5)
            cx1, cy1 = min(w - 2, x1 + 32), min(h - 2, y1 + 5)
            cg = gray_f[cy0:cy1, cx0:cx1]
            ced = edges[cy0:cy1, cx0:cx1]
            c_ink = (ced > 0) | (cg < float(np.percentile(cg, 25)))
            c_pm = ~(cv2.dilate(c_ink.astype(np.uint8), dil_k7) > 0)
            if int(np.count_nonzero(c_pm)) >= 24:
                c_ir = float(np.median(paper_illum_resid[cy0:cy1, cx0:cx1][c_pm]))
                c_cr = float(np.median(cr_resid[cy0:cy1, cx0:cx1][c_pm]))
                c_cb = float(np.median(cb_resid[cy0:cy1, cx0:cx1][c_pm]))
                c_pn = float(np.std(hf_resid[cy0:cy1, cx0:cx1][c_pm]))
                c_e90 = float(np.mean(ela90_y[cy0:cy1, cx0:cx1][c_pm]))
                c_e95 = float(np.mean(ela95_y[cy0:cy1, cx0:cx1][c_pm]))
            else:
                c_ir = float(np.median(paper_illum_resid[cy0:cy1, cx0:cx1]))
                c_cr = float(np.median(cr_resid[cy0:cy1, cx0:cx1]))
                c_cb = float(np.median(cb_resid[cy0:cy1, cx0:cx1]))
                c_pn = float(np.std(hf_resid[cy0:cy1, cx0:cx1]))
                c_e90 = float(np.mean(ela90_y[cy0:cy1, cx0:cx1]))
                c_e95 = float(np.mean(ela95_y[cy0:cy1, cx0:cx1]))
            col_records.append(
                {
                    "x0": float(x0),
                    "cx": 0.5 * (x0 + x1),
                    "sharp": ink_sharp,
                    "log_sharp": log_sharp,
                    "grad_ratio": grad_ratio,
                    "bg_ir": c_ir,
                    "chroma": math.hypot(c_cr, c_cb),
                    "pn": c_pn,
                    "e90": c_e90,
                    "e95": c_e95,
                    "ink_dark": b_ink_dark,
                }
            )

        # Padded patch (inner pad=10px covering edited paste area) vs outer ring (10..22px recipient paper)
        px0, py0 = max(2, x0 - 10), max(2, y0 - 10)
        px1, py1 = min(w - 2, x1 + 10), min(h - 2, y1 + 10)
        ox0, oy0 = max(0, px0 - 12), max(0, py0 - 12)
        ox1, oy1 = min(w, px1 + 12), min(h, py1 + 12)
        if ox1 - ox0 <= (px1 - px0) + 4 or oy1 - oy0 <= (py1 - py0) + 4:
            continue

        in_g = gray_f[py0:py1, px0:px1]
        in_hf = hf_resid[py0:py1, px0:px1]
        in_gm = grad_mag[py0:py1, px0:px1]
        in_e90 = ela90_y[py0:py1, px0:px1]
        in_e75 = ela75_y[py0:py1, px0:px1]
        in_yc = ycrcb[py0:py1, px0:px1]

        ring_mask = np.ones((oy1 - oy0, ox1 - ox0), dtype=bool)
        ring_mask[py0 - oy0 : py1 - oy0, px0 - ox0 : px1 - ox0] = False
        out_g = gray_f[oy0:oy1, ox0:ox1][ring_mask]
        out_hf = hf_resid[oy0:oy1, ox0:ox1][ring_mask]
        out_gm = grad_mag[oy0:oy1, ox0:ox1][ring_mask]
        out_e90 = ela90_y[oy0:oy1, ox0:ox1][ring_mask]
        out_e75 = ela75_y[oy0:oy1, ox0:ox1][ring_mask]
        out_cr = ycrcb[oy0:oy1, ox0:ox1, 1][ring_mask]
        out_cb = ycrcb[oy0:oy1, ox0:ox1, 2][ring_mask]

        in_pmask = (in_g >= global_paper_cut) & (in_gm < 24.0)
        out_pmask = (out_g >= global_paper_cut) & (out_gm < 24.0)
        if int(np.count_nonzero(in_pmask)) < 24:
            in_pmask = in_g >= float(np.percentile(in_g, 55))
        if int(np.count_nonzero(out_pmask)) < 24:
            out_pmask = out_g >= float(np.percentile(out_g, 55))

        in_bg = float(np.median(in_g[in_pmask]))
        out_bg = float(np.median(out_g[out_pmask]))
        in_cr = float(np.median(in_yc[:, :, 1][in_pmask]))
        in_cb = float(np.median(in_yc[:, :, 2][in_pmask]))
        out_cr_m = float(np.median(out_cr[out_pmask]))
        out_cb_m = float(np.median(out_cb[out_pmask]))
        in_pn = float(np.std(in_hf[in_pmask]))
        out_pn = float(np.std(out_hf[out_pmask]))

        # Paper-only seam gradient along the 3px perimeter of padded patch
        rim = np.concatenate(
            [in_gm[:3, :].ravel(), in_gm[-3:, :].ravel(), in_gm[:, :3].ravel(), in_gm[:, -3:].ravel()]
        )
        rim_g = np.concatenate(
            [in_g[:3, :].ravel(), in_g[-3:, :].ravel(), in_g[:, :3].ravel(), in_g[:, -3:].ravel()]
        )
        rim_paper = rim[rim_g >= global_paper_cut]
        seam_v = (
            float(np.percentile(rim_paper, 80)) - float(np.percentile(out_gm[out_pmask], 50))
            if rim_paper.size >= 12
            else 0.0
        )

        r_bg_delta.append(abs(in_bg - out_bg))
        r_ch_delta.append(math.hypot(in_cr - out_cr_m, in_cb - out_cb_m))
        r_noise_ratio.append(abs(math.log((in_pn + 0.3) / (out_pn + 0.3))))
        r_noise_delta.append(in_pn - out_pn)
        r_ela90_delta.append(abs(float(np.mean(in_e90)) - float(np.mean(out_e90))))
        r_ela75_delta.append(abs(float(np.mean(in_e75)) - float(np.mean(out_e75))))
        r_seam_grad.append(seam_v)
        r_is_num.append(bool(tok["is_numeric"]))

    if not t_ink_sharp:
        for k in FEATURE_GROUPS["ocr_numeric_tokens"]:
            feats[k] = 0.0
    else:
        a_sh = np.asarray(t_ink_sharp, dtype=np.float64)
        a_lsh = np.asarray(t_log_sharp, dtype=np.float64)
        a_gr = np.asarray(t_grad_ratio, dtype=np.float64)
        a_pn = np.asarray(t_paper_noise, dtype=np.float64)
        a_el = np.asarray(t_ela90, dtype=np.float64)
        a_bg = np.asarray(t_bg_delta, dtype=np.float64)
        a_ch = np.asarray(t_chroma_delta, dtype=np.float64)
        a_ic = np.asarray(t_ink_contrast, dtype=np.float64)
        nmask = np.asarray(t_is_num, dtype=bool)
        if not nmask.any():
            nmask = np.ones(len(a_sh), dtype=bool)

        # Compute z-scores strictly WITHIN numeric tokens so short digits never compare against long subject names
        nz_sh = _robust_z_scores(a_sh[nmask], floor_scale=2.0)
        nz_lsh = _robust_z_scores(a_lsh[nmask], floor_scale=0.05)
        nz_gr = _robust_z_scores(a_gr[nmask], floor_scale=0.05)
        nz_pn = _robust_z_scores(a_pn[nmask], floor_scale=0.15)
        nz_el = _robust_z_scores(a_el[nmask], floor_scale=0.05)
        nz_bg = _robust_z_scores(a_bg[nmask], floor_scale=0.35)
        nz_ch = _robust_z_scores(a_ch[nmask], floor_scale=0.25)
        nz_ic = _robust_z_scores(a_ic[nmask], floor_scale=2.0)
        az_sh = _robust_z_scores(a_sh, floor_scale=2.0)

        # Same-column peer comparison across table columns (marks/max/grade columns)
        col_sharp_z, col_lsh_z, col_gr_z, col_bg_z, col_ch_z, col_pn_z, col_e90_z, col_e95_z, col_dark_z, col_x0_dev = (
            [0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0]
        )
        if len(col_records) >= 3:
            sorted_c = sorted(col_records, key=lambda d: d["x0"])
            col_clusters: list[list[dict[str, float]]] = [[sorted_c[0]]]
            for cr in sorted_c[1:]:
                if abs(cr["x0"] - col_clusters[-1][-1]["x0"]) <= 35.0:
                    col_clusters[-1].append(cr)
                else:
                    col_clusters.append([cr])
            for grp in col_clusters:
                if len(grp) < 3:
                    continue
                col_sharp_z.append(float(np.max(np.abs(_robust_z_scores(np.array([g["sharp"] for g in grp]), 2.0)))))
                col_lsh_z.append(float(np.max(np.abs(_robust_z_scores(np.array([g["log_sharp"] for g in grp]), 0.05)))))
                col_gr_z.append(float(np.max(np.abs(_robust_z_scores(np.array([g["grad_ratio"] for g in grp]), 0.05)))))
                col_bg_z.append(float(np.max(np.abs(_robust_z_scores(np.array([g["bg_ir"] for g in grp]), 0.4)))))
                col_ch_z.append(float(np.max(np.abs(_robust_z_scores(np.array([g["chroma"] for g in grp]), 0.25)))))
                col_pn_z.append(float(np.max(np.abs(_robust_z_scores(np.array([g["pn"] for g in grp]), 0.12)))))
                col_e90_z.append(float(np.max(np.abs(_robust_z_scores(np.array([g["e90"] for g in grp]), 0.04)))))
                col_e95_z.append(float(np.max(np.abs(_robust_z_scores(np.array([g["e95"] for g in grp]), 0.04)))))
                col_dark_z.append(float(np.max(np.abs(_robust_z_scores(np.array([g["ink_dark"] for g in grp]), 2.0)))))
                x0s = np.array([g["x0"] for g in grp])
                col_x0_dev.append(float(np.max(np.abs(x0s - np.median(x0s)))))

        # Sub-pixel ink-centroid vertical alignment residuals across table rows
        subpix_resids: list[float] = []
        if len(subpix_geoms) >= 4:
            med_sh = max(float(np.median([g[1] for g in subpix_geoms])), 8.0)
            sorted_sg = sorted(subpix_geoms, key=lambda t: t[0])
            s_rows: list[list[float]] = [[sorted_sg[0][0]]]
            for cy_v, _ in sorted_sg[1:]:
                if abs(cy_v - s_rows[-1][-1]) <= 0.55 * med_sh:
                    s_rows[-1].append(cy_v)
                else:
                    s_rows.append([cy_v])
            for sgrp in s_rows:
                if len(sgrp) >= 3:
                    rm = float(np.median(sgrp))
                    for cy_v in sgrp:
                        subpix_resids.append(abs(cy_v - rm) / med_sh)

        feats.update(
            {
                "num_tok_ink_sharp_max_abs_z": float(np.max(np.abs(nz_sh))),
                "num_tok_ink_sharp_min_z": float(np.min(nz_sh)),
                "num_tok_ink_sharp_max_z": float(np.max(nz_sh)),
                "num_tok_paper_noise_max_abs_z": float(np.max(np.abs(nz_pn))),
                "num_tok_paper_noise_min_z": float(np.min(nz_pn)),
                "num_tok_paper_noise_max_z": float(np.max(nz_pn)),
                "num_tok_ela_max_z": float(np.max(nz_el)),
                "num_tok_ela_max_abs": float(np.max(a_el[nmask])),
                "num_tok_bg_delta_max": float(np.max(a_bg[nmask])),
                "num_tok_bg_delta_max_z": float(np.max(nz_bg)),
                "num_tok_chroma_delta_max": float(np.max(a_ch[nmask])),
                "num_tok_chroma_delta_max_z": float(np.max(nz_ch)),
                "num_tok_ink_contrast_max_abs_z": float(np.max(np.abs(nz_ic))),
                "all_tok_ink_sharp_max_abs_z": float(np.max(np.abs(az_sh))),
                "col_tok_sharp_max_abs_z": max(col_sharp_z),
                "col_tok_bg_max_abs_z": max(col_bg_z),
                "col_tok_chroma_max_abs_z": max(col_ch_z),
                "col_tok_noise_max_abs_z": max(col_pn_z),
                "col_tok_ela90_max_abs_z": max(col_e90_z),
                "col_tok_ela95_max_abs_z": max(col_e95_z),
                "col_tok_ink_dark_max_abs_z": max(col_dark_z),
                "col_tok_x0_align_max_dev": max(col_x0_dev),
                "num_tok_log_sharp_max_abs_z": float(np.max(np.abs(nz_lsh))),
                "num_tok_log_sharp_min_z": float(np.min(nz_lsh)),
                "num_tok_log_sharp_max_z": float(np.max(nz_lsh)),
                "num_tok_grad_ratio_max_abs_z": float(np.max(np.abs(nz_gr))),
                "num_tok_grad_ratio_min_z": float(np.min(nz_gr)),
                "col_tok_log_sharp_max_abs_z": max(col_lsh_z),
                "col_tok_grad_ratio_max_abs_z": max(col_gr_z),
                "subpix_row_cy_resid_max": float(max(subpix_resids)) if subpix_resids else 0.0,
            }
        )

    if not r_bg_delta:
        for k in FEATURE_GROUPS["ring_and_alignment"]:
            feats[k] = 0.0
    else:
        rg_bg = np.asarray(r_bg_delta, dtype=np.float64)
        rg_ch = np.asarray(r_ch_delta, dtype=np.float64)
        rg_nr = np.asarray(r_noise_ratio, dtype=np.float64)
        rg_nd = np.asarray(r_noise_delta, dtype=np.float64)
        rg_e90 = np.asarray(r_ela90_delta, dtype=np.float64)
        rg_e75 = np.asarray(r_ela75_delta, dtype=np.float64)
        rg_sm = np.asarray(r_seam_grad, dtype=np.float64)
        rmask = np.asarray(r_is_num, dtype=bool)
        if not rmask.any():
            rmask = np.ones(len(rg_bg), dtype=bool)

        rz_bg = _robust_z_scores(rg_bg, floor_scale=0.35)
        rz_ch = _robust_z_scores(rg_ch, floor_scale=0.25)
        rz_nd = _robust_z_scores(rg_nd, floor_scale=0.15)
        rz_e90 = _robust_z_scores(rg_e90, floor_scale=0.04)
        rz_e75 = _robust_z_scores(rg_e75, floor_scale=0.05)
        rz_sm = _robust_z_scores(rg_sm, floor_scale=0.4)

        nrz_bg = _robust_z_scores(rg_bg[rmask], floor_scale=0.35)
        nrz_ch = _robust_z_scores(rg_ch[rmask], floor_scale=0.25)
        nrz_nd = _robust_z_scores(rg_nd[rmask], floor_scale=0.15)
        nrz_e90 = _robust_z_scores(rg_e90[rmask], floor_scale=0.04)
        nrz_sm = _robust_z_scores(rg_sm[rmask], floor_scale=0.4)

        # Horizontal row baseline & height alignment residuals
        cy_resids: list[float] = []
        h_devs: list[float] = []
        if len(valid_tok_geoms) >= 4:
            med_h = max(float(np.median([g[1] for g in valid_tok_geoms])), 8.0)
            sorted_t = sorted(valid_tok_geoms, key=lambda t: t[0])
            row_clusters: list[list[tuple[float, float]]] = [[sorted_t[0]]]
            for item in sorted_t[1:]:
                if abs(item[0] - row_clusters[-1][-1][0]) <= 0.55 * med_h:
                    row_clusters[-1].append(item)
                else:
                    row_clusters.append([item])
            for grp in row_clusters:
                if len(grp) < 3:
                    continue
                row_cy = float(np.median([x[0] for x in grp]))
                row_bh = max(float(np.median([x[1] for x in grp])), 8.0)
                for cy, bh in grp:
                    cy_resids.append(abs(cy - row_cy) / med_h)
                    h_devs.append(abs(bh - row_bh) / row_bh)

        cy_arr = np.asarray(cy_resids if cy_resids else [0.0], dtype=np.float64)
        hd_arr = np.asarray(h_devs if h_devs else [0.0], dtype=np.float64)

        feats.update(
            {
                "ring_bg_delta_max": float(np.max(rg_bg)),
                "ring_bg_delta_max_z": float(np.max(rz_bg)),
                "ring_bg_delta_p95": float(np.percentile(rg_bg, 95)),
                "ring_chroma_delta_max": float(np.max(rg_ch)),
                "ring_chroma_delta_max_z": float(np.max(rz_ch)),
                "ring_paper_noise_ratio_max": float(np.max(rg_nr)),
                "ring_paper_noise_delta_max_abs_z": float(np.max(np.abs(rz_nd))),
                "ring_paper_noise_min_z": float(np.min(rz_nd)),
                "ring_ela90_delta_max": float(np.max(rg_e90)),
                "ring_ela90_delta_max_z": float(np.max(rz_e90)),
                "ring_ela75_delta_max_z": float(np.max(rz_e75)),
                "ring_seam_grad_max": float(np.max(rg_sm)),
                "ring_seam_grad_max_z": float(np.max(rz_sm)),
                "num_ring_bg_delta_max": float(np.max(rg_bg[rmask])),
                "num_ring_bg_delta_max_z": float(np.max(nrz_bg)),
                "num_ring_chroma_delta_max": float(np.max(rg_ch[rmask])),
                "num_ring_chroma_delta_max_z": float(np.max(nrz_ch)),
                "num_ring_noise_ratio_max": float(np.max(rg_nr[rmask])),
                "num_ring_noise_delta_max_abs_z": float(np.max(np.abs(nrz_nd))),
                "num_ring_ela90_max_z": float(np.max(nrz_e90)),
                "num_ring_seam_grad_max_z": float(np.max(nrz_sm)),
                "row_cy_resid_max": float(np.max(cy_arr)),
                "row_cy_resid_p95": float(np.percentile(cy_arr, 95)),
                "row_h_ratio_dev_max": float(np.max(hd_arr)),
                "row_h_ratio_dev_p95": float(np.percentile(hd_arr, 95)),
            }
        )

    # 6. JPEG 8x8 block-grid & FFT frequency forensics (6)
    h8 = (h // 8) * 8
    w8 = (w // 8) * 8
    g8 = gray_f[:h8, :w8]
    dx = np.abs(np.diff(g8, axis=1))
    dy = np.abs(np.diff(g8, axis=0))
    b_cols = np.arange(dx.shape[1]) % 8 == 7
    b_rows = np.arange(dy.shape[0]) % 8 == 7
    bound_e = 0.5 * (float(np.mean(dx[:, b_cols])) + float(np.mean(dy[b_rows, :])))
    inter_e = 0.5 * (float(np.mean(dx[:, ~b_cols])) + float(np.mean(dy[~b_rows, :])))
    blockiness_ratio = bound_e / max(inter_e, 0.1)

    tile_blk: list[float] = []
    tile_fft: list[float] = []
    for y in range(my, h8 - my - 64 + 1, 64):
        for x in range(mx, w8 - mx - 64 + 1, 64):
            tg = g8[y : y + 64, x : x + 64]
            tdx = np.abs(np.diff(tg, axis=1))
            tdy = np.abs(np.diff(tg, axis=0))
            tb_c = np.arange(tdx.shape[1]) % 8 == 7
            tb_r = np.arange(tdy.shape[0]) % 8 == 7
            t_be = 0.5 * (float(np.mean(tdx[:, tb_c])) + float(np.mean(tdy[tb_r, :])))
            t_ie = 0.5 * (float(np.mean(tdx[:, ~tb_c])) + float(np.mean(tdy[~tb_r, :])))
            tile_blk.append(t_be / max(t_ie, 0.1))

            f = np.fft.fftshift(np.fft.fft2(tg - np.mean(tg)))
            pwr = np.abs(f) ** 2
            yy, xx = np.ogrid[:64, :64]
            rad = np.sqrt((yy - 32) ** 2 + (xx - 32) ** 2)
            tot_p = float(np.sum(pwr))
            hf_p = float(np.sum(pwr[rad >= 18.0]))
            tile_fft.append(hf_p / max(tot_p, 1.0))

    tb_arr = np.asarray(tile_blk if tile_blk else [blockiness_ratio], dtype=np.float64)
    tf_arr = np.asarray(tile_fft if tile_fft else [0.0], dtype=np.float64)
    tb_z = _robust_z_scores(tb_arr, floor_scale=0.02)
    tf_z = _robust_z_scores(tf_arr, floor_scale=0.005)

    fg = np.fft.fftshift(np.fft.fft2(gray_f - float(np.mean(gray_f))))
    gpwr = np.abs(fg) ** 2
    cy_g, cx_g = h // 2, w // 2
    yy_g, xx_g = np.ogrid[:h, :w]
    rad_g = np.sqrt((yy_g - cy_g) ** 2 + (xx_g - cx_g) ** 2)
    r_cut = 0.30 * min(h, w)
    fft_hf_ratio = float(np.sum(gpwr[rad_g >= r_cut]) / max(float(np.sum(gpwr)), 1.0))

    feats.update(
        {
            "jpeg_grid_blockiness_ratio": float(blockiness_ratio),
            "jpeg_grid_tile_var": float(np.var(tb_arr)),
            "jpeg_grid_max_tile_z": float(np.max(tb_z)),
            "jpeg_grid_min_tile_z": float(np.min(tb_z)),
            "fft_hf_energy_ratio": fft_hf_ratio,
            "fft_hf_tile_max_z": float(np.max(np.abs(tf_z))),
        }
    )

    for fname in ALL_STAGE3_FEATURES:
        val = float(feats[fname])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite feature '{fname}'={val!r} for {image_path}")

    return feats

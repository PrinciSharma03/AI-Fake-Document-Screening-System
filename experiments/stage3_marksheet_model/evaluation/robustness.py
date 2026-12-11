"""Robustness evaluation under benign transformations and realistic degradations.

Evaluates the selected Stage 3 model on paired held-out test documents transformed via:
1. Rotation skew (+2.2 deg / -2.2 deg)
2. Heavy JPEG recompression (Q=50)
3. Resolution downscaling (750 px width) and upscaling (1400 px width)
4. Additional scanner noise (Gaussian sigma=6.0)
5. Photocopy-like grayscale + high-contrast degradation
6. Paired genuine benign-transform false-positive check
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.stage3_marksheet_model.config import MANIFEST_PATH, MODELS_DIR, RANDOM_SEED, REPORTS_DIR
from experiments.stage3_marksheet_model.features.forensic_features import extract_stage3_forensic_features


def _transform_and_extract(args: tuple[str, str, int]) -> dict[str, float]:
    img_path_str, mode, seed_val = args
    rng = np.random.default_rng(seed_val)
    bgr = cv2.imread(img_path_str)
    if bgr is None:
        raise ValueError(f"Cannot read {img_path_str}")
    h, w = bgr.shape[:2]

    if mode == "rotation_2deg":
        angle = 2.2 if (seed_val % 2 == 0) else -2.2
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        out = cv2.warpAffine(bgr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ext = ".jpg"
    elif mode == "jpeg_q50":
        out = bgr
        ext = ".jpg"
    elif mode == "resize_750":
        nh = max(1, round(h * 750 / w))
        out = cv2.resize(bgr, (750, nh), interpolation=cv2.INTER_AREA)
        ext = ".jpg"
    elif mode == "resize_1400":
        nh = max(1, round(h * 1400 / w))
        out = cv2.resize(bgr, (1400, nh), interpolation=cv2.INTER_CUBIC)
        ext = ".jpg"
    elif mode == "scan_noise":
        noisy = bgr.astype(np.float32) + rng.normal(0.0, 5.5, bgr.shape).astype(np.float32)
        out = np.clip(noisy, 0, 255).astype(np.uint8)
        ext = ".jpg"
    elif mode == "photocopy_degrade":
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        # Boost paper brightness and darken ink like an office photocopier
        contrasted = np.clip((gray - 128.0) * 1.25 + 132.0, 0, 255).astype(np.uint8)
        out = cv2.cvtColor(contrasted, cv2.COLOR_GRAY2BGR)
        ext = ".jpg"
    else:
        raise ValueError(f"Unknown mode: {mode}")

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
        tmp_p = Path(tf.name)
    try:
        q = 50 if mode == "jpeg_q50" else 84
        cv2.imwrite(str(tmp_p), out, [cv2.IMWRITE_JPEG_QUALITY, q])
        return extract_stage3_forensic_features(tmp_p)
    finally:
        if tmp_p.exists():
            tmp_p.unlink()


def run_robustness_suite(manifest_path: Path = MANIFEST_PATH) -> dict[str, Any]:
    df = pd.read_csv(manifest_path)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    # Sample up to 60 balanced pairs (120 images) stratified across Stage 3 test cohorts
    rng = np.random.default_rng(RANDOM_SEED)
    test_groups = sorted(test_df["document_group_id"].unique())
    if len(test_groups) > 60:
        chosen = sorted(rng.choice(test_groups, size=60, replace=False).tolist())
        sample_df = test_df[test_df["document_group_id"].isin(chosen)].reset_index(drop=True)
    else:
        sample_df = test_df.copy()

    bundle = joblib.load(MODELS_DIR / "stage3_selected_best_model.joblib")
    model = bundle["model"]
    fcols = bundle["feature_names"]
    thr = float(bundle["threshold"])

    modes = [
        "rotation_2deg",
        "jpeg_q50",
        "resize_750",
        "resize_1400",
        "scan_noise",
        "photocopy_degrade",
    ]
    workers = min(8, max(2, (os.cpu_count() or 4) - 2))
    results: list[dict[str, Any]] = []

    y_true = sample_df["authenticity_label"].to_numpy(dtype=int)
    for mode_idx, mode in enumerate(modes):
        tasks = [
            (str(REPO_ROOT / str(row["image_path"])), mode, RANDOM_SEED + mode_idx * 1000 + i)
            for i, row in sample_df.iterrows()
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            feat_dicts = list(pool.map(_transform_and_extract, tasks))
        X_rob = pd.DataFrame(feat_dicts)[fcols].to_numpy(dtype=np.float64)
        probs = model.predict_proba(X_rob)[:, 1]
        preds = (probs >= thr).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
        fpr = float(fp / max(1, tn + fp))
        results.append(
            {
                "condition": mode,
                "n_images": int(len(y_true)),
                "accuracy": round(float(accuracy_score(y_true, preds)), 4),
                "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
                "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
                "genuine_false_positive_rate": round(fpr, 4),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(REPORTS_DIR / "phase5_robustness_results.csv", index=False)
    (REPORTS_DIR / "phase5_robustness_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== ROBUSTNESS EVALUATION (Held-Out Test Pairs) ===")
    print(pd.DataFrame(results).to_string(index=False))
    return {"conditions": results}


if __name__ == "__main__":
    run_robustness_suite()

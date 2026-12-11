"""Parallel batch extraction of Stage 3 layout-agnostic forensic features."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.stage3_marksheet_model.config import FEATURES_CSV_PATH, MANIFEST_PATH
from experiments.stage3_marksheet_model.features.forensic_features import (
    ALL_STAGE3_FEATURES,
    extract_stage3_forensic_features,
)


def _extract_one(row_dict: dict[str, Any]) -> dict[str, Any]:
    img_abs = REPO_ROOT / str(row_dict["image_path"])
    feats = extract_stage3_forensic_features(img_abs)
    return {**row_dict, **feats}


def extract_all_features(
    manifest_path: Path = MANIFEST_PATH,
    output_csv: Path = FEATURES_CSV_PATH,
    max_workers: int | None = None,
) -> pd.DataFrame:
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    df = pd.read_csv(manifest_path)
    records = df.to_dict("records")
    workers = max_workers or min(8, max(2, (os.cpu_count() or 4) - 2))

    t0 = time.perf_counter()
    print(f"Starting batch feature extraction for {len(records)} images using {workers} workers...", flush=True)
    results: list[dict[str, Any]] = [{} for _ in range(len(records))]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        future_to_idx = {pool.submit(_extract_one, rec): idx for idx, rec in enumerate(records)}
        completed = 0
        for fut in as_completed(future_to_idx):
            idx = future_to_idx[fut]
            results[idx] = fut.result()
            completed += 1
            if completed % 200 == 0 or completed == len(records):
                elapsed = time.perf_counter() - t0
                print(f"Extracted {completed}/{len(records)} images ({elapsed:.1f}s, workers={workers})", flush=True)

    out_df = pd.DataFrame(results)
    if out_df[list(ALL_STAGE3_FEATURES)].isna().any().any():
        raise ValueError("Extracted Stage 3 feature table contains NaN values.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)
    print(f"Saved {len(out_df)} feature rows ({len(ALL_STAGE3_FEATURES)} features) to {output_csv}")
    return out_df


if __name__ == "__main__":
    extract_all_features()

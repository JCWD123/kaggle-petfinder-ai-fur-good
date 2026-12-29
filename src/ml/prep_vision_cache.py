#!/usr/bin/env python3
"""Pre-decode Pawpularity 9,912 images to a fast uint8 RGB numpy cache for GPU training.

Run with CPU env (`D:\\minianaconda\\python.exe`, which has OpenCV) via `tools/gpuq.py --cpu`.
Reads read-only images from PETFINDER_DATA_DIR/petfinder-pawpularity-score/train/.
"""

from __future__ import annotations

import concurrent.futures
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ml.config import (
    FROZEN_PAWPULARITY_FOLDS,
    PAWPULARITY_DATA_DIR,
    VISION_IMAGE_SIZE,
    WORK_DIR,
)


def _decode_one(args: tuple[int, str, int]) -> tuple[int, np.ndarray]:
    idx, path_str, size = args
    img = cv2.imread(path_str, cv2.IMREAD_COLOR)
    if img is None:
        return idx, np.zeros((size, size, 3), dtype=np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return idx, img


def main() -> int:
    t0 = time.perf_counter()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    out_npy = WORK_DIR / f"pawpularity_{VISION_IMAGE_SIZE}.npy"
    out_meta = WORK_DIR / "pawpularity_meta.parquet"

    folds = pd.read_csv(FROZEN_PAWPULARITY_FOLDS)
    raw = pd.read_csv(PAWPULARITY_DATA_DIR / "train.csv")
    merged = folds.merge(raw.drop(columns=["Pawpularity"]), on="Id", validate="one_to_one")
    assert len(merged) == 9912, f"Expected 9912 rows, got {len(merged)}"

    if out_npy.exists() and out_meta.exists():
        existing = pd.read_parquet(out_meta)
        if len(existing) == len(merged) and (existing["Id"].astype(str) == merged["Id"].astype(str)).all():
            print(f"[prep_vision_cache] Cache already fresh at {out_npy}")
            return 0

    img_dir = PAWPULARITY_DATA_DIR / "train"
    tasks = [
        (i, str(img_dir / f"{img_id}.jpg"), VISION_IMAGE_SIZE)
        for i, img_id in enumerate(merged["Id"].astype(str).tolist())
    ]

    arr = np.empty((len(tasks), VISION_IMAGE_SIZE, VISION_IMAGE_SIZE, 3), dtype=np.uint8)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for idx, img in ex.map(_decode_one, tasks, chunksize=32):
            arr[idx] = img

    np.save(out_npy, arr)
    merged.to_parquet(out_meta, index=False)
    dt = time.perf_counter() - t0
    print(f"[prep_vision_cache] Saved {arr.shape} uint8 ({out_npy.stat().st_size / 1e6:.1f} MB) in {dt:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

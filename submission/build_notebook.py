#!/usr/bin/env python3
"""Build the 100% standalone, reproducible Kaggle Notebook for PetFinder.my — AI Fur Good.

Writes: submission/furfund_studio_kaggle_notebook.ipynb (nbformat v4)

Design guarantees (red-team verified):
  - Runs cleanly on an isolated Kaggle kernel with ONLY competition inputs mounted (zero repo files required).
  - Inlines strict fail-closed evaluation gates matching eval/eval_gate.py (exact IDs, exact 5 folds,
    exact LF-normalized SHA256 verification, unclipped finite [0, 1] probability checks, valid speed classes).
  - Clearly distinguishes the standalone competition-only fast run (21/50-feat tabular+TF-IDF/SVD +
    12-diag Pawpularity baseline) from the full 23/87-feat multimodal release replay & GPU training.
  - Hydrates COMPLETE feature vectors (zero 49-feature zero-filling) matching the production serving engine identically.
  - In MODE='full_train', fails explicitly if src/ml/ scripts are absent, stages repo files into writable
    storage, sets child PYTHONPATH to include stage_dir/src, propagates PETFINDER_DATA_DIR, and replays
    outputs from stage_dir/.local/ml_work and stage_dir/artifacts/release.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_NB = REPO_ROOT / "submission" / "furfund_studio_kaggle_notebook.ipynb"


def build_cells() -> list:
    cells = []

    # 1. Title & Overview
    cells.append(
        new_markdown_cell(
            """# FurFund Studio — Standalone Reproducible ML Pipeline
**PetFinder.my — AI Fur Good Hackathon (`petfinder-ai-fur-good`)**

This notebook supports **two clearly separated execution paths**:
1. **Standalone Competition-Only Fast Run (`MODE = "fast_repro"`, competition inputs only — zero repo files required)**: Executes in `< 60s` on CPU to verify dual-dataset observational EDA, deterministic zero-leakage 5-fold `RescuerID` StratifiedGroupKFold & Pawpularity StratifiedKFold splits, a CPU 12-diagnostic Pawpularity LightGBM baseline (`RMSE ~20.60`), and `21/50`-feature tabular + TF-IDF/SVD (`16` SVD dims, `9` monotonic constraints, no ViT-Tiny or Google NLP JSONs) LightGBMs (`ROC-AUC ~0.748`) through all inline fail-closed anti-shortcut gates, complete-feature TreeSHAP, and unit-economics math.
2. **Full 23/87-Feature Multimodal Release Replay & Training**: Replays the verified `furfund-ml-v1.1` release artifacts (when repository files `src/ml/`, `eval/frozen_rescuer_folds.csv`, `eval/frozen_pawpularity_folds.csv`, `artifacts/release/`, and `.local/ml_work/oof_*.parquet` are present), or retrains the full 5-fold ViT-Tiny (`Apache-2.0`) + INT8 ONNX + 87-feature LightGBM pipeline from scratch on GPU when `MODE = "full_train"`.

### Verified Full 23/87-Feature Release Metrics (`furfund-ml-v1.1`, All 5 Fail-Closed Gates `PASS`)
| Component | Validation Split & Protocol | Verified OOF Metrics | Anti-Shortcut Gate |
| :--- | :--- | :--- | :--- |
| **Model #2: Multi-Task ViT-Tiny (`Apache-2.0`, 5-Fold INT8 ONNX OOF)** | Frozen 5-fold Pawpularity SKF (`9,912` images, 12% inner-val selection, `B=1` parity `0.00000000`); shipped `5.901 MB` student uses same ViT-Tiny + QUInt8 quantization (`64-d` embedding) | **RMSE `18.82208`**, MAE `13.9838`, R² `0.16443`, Pearson `r = 0.43576`, 12-diag mean ROC-AUC **`0.87044`** *(5-fold FP32 ref: RMSE `18.63939`, `r = 0.44338`, diag AUC `0.87387`, SwapGuard `r = 0.00381`)* | SwapGuard **PASS** (`r = 0.00453`, `swap_rmse = 23.72443`) |
| **Model #1: 87-Feat Monotone Multimodal LightGBM** | Frozen 5-fold `RescuerID` StratifiedGroupKFold (`14,993` pets, `5,595` rescuers, `0` leaked rescuers); 15 listing levers monotone (`Fee` unconstrained) | **ROC-AUC `0.77077`**, PR-AUC **`0.55879`**, QWK **`0.40331`**, Brier **`0.16349`**, ECE **`0.00905`** | SwapGuard **PASS** (`swap_roc_auc = 0.50668` in `[0.47, 0.53]`, `abs(swap_qwk) = 0.01535 <= 0.03`) |
| **Immutable-Only 23-Feat Baseline** | Same frozen 5-fold `RescuerID` SGKF | ROC-AUC `0.73352`, PR-AUC `0.50721`, QWK `0.36174`, Brier `0.17344`, ECE `0.00730` | SwapGuard **PASS** (`0.51111`) |
| **Modifiable Listing Lift (`Full − Immutable`)** | `RescuerID`-clustered paired bootstrap | **`+0.03724` ROC-AUC** (95% CI `[+0.02639, +0.04631]`), **`+0.05158` PR-AUC** (95% CI `[+0.03508, +0.06739]`), **`+0.04156` QWK** (unrounded OOF diff) | CounterfactualGuard **PASS** (`mod_swapped_roc_auc = 0.66258 <= 0.73352 + 0.005`) |
| **Live Sentiment Surrogate Parity** | Same frozen 5-fold `RescuerID` SGKF (zero Google NLP JSON at serving) | ROC-AUC **`0.76962`**, QWK **`0.40230`** | Serving parity within `-0.00115` AUC |
| **Serving Footprint & Multi-Tier Benchmarks** | `12.396 MB` total (`12.387 MB` across 7 SHA256 payloads + `manifest.json`), zero PyTorch runtime | **Offline stage sum**: `26.77 ms` p50 / `31.61 ms` p95 (`3.54 ms` triage + `23.22 ms` 1-pass ONNX/OpenCV/twins, `226.5 MB` RSS). **Live VPS (`sf-us`, 1 vCPU/1 GiB)**: `46.58 ms` p50 triage, `~1.26 s` dual-pass photo+enhance, **`281.8 MB` RSS**. **Workstation WebApp**: `368.8 ms` dual-pass photo, `391.8 MB` RSS. | **`$6/mo` per 1,000 active users** (`RM 26.70/mo`, `$0.00/req`; simulated SQLite pledges in demo) |
"""
        )
    )

    # 2. Environment, Auto-Path Resolution, Full-Train Staging & Strict Inline Fail-Closed Gates
    cells.append(
        new_code_cell(
            """import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

# Mode toggle (backward compatible with FAST_KAGGLE_REPRO env var)
_fast_env = os.environ.get("FAST_KAGGLE_REPRO", "1").strip().lower() not in ("0", "false", "no")
MODE = os.environ.get("FURFUND_NB_MODE", "fast_repro" if _fast_env else "full_train").strip().lower()
FAST_KAGGLE_REPRO = MODE != "full_train"

# Exact 64-char LF-normalized SHA256 hashes of frozen validation fold CSVs
EXPECTED_RESCUER_FOLDS_LF_SHA256 = "8a5d367ffaf68b4709aa31b43d9d8cd6867257baf68b412e8a03aaf53ee19df6"
EXPECTED_PAW_FOLDS_LF_SHA256 = "1ade0f64e360aabb48b401fd7d173e22413dd70e61bf03abb0794e99cc143e26"


def resolve_paths() -> dict[str, Path | None]:
    \"\"\"Auto-detect Kaggle competition input mounts cleanly with local workstation fallback.\"\"\"
    cwd = Path.cwd().resolve()
    repo_candidates = [cwd, cwd.parent]
    if os.environ.get("FURFUND_REPO_ROOT"):
        repo_candidates.insert(0, Path(os.environ["FURFUND_REPO_ROOT"]))
    repo_root = next((p for p in repo_candidates if (p / "eval" / "eval_gate.py").exists()), None)

    env_data = Path(os.environ.get("PETFINDER_DATA_DIR", r"D:\\kaggle-data\\petfinder-ai-fur-good"))
    ap_candidates = [
        Path("/kaggle/input/petfinder-ai-fur-good/petfinder-adoption-prediction"),
        Path("/kaggle/input/competitions/petfinder-ai-fur-good/petfinder-adoption-prediction"),
        Path("/kaggle/input/petfinder-ai-fur-good"),
        Path("/kaggle/input/competitions/petfinder-ai-fur-good"),
        Path("/kaggle/input/petfinder-adoption-prediction"),
        env_data / "petfinder-adoption-prediction",
        env_data,
    ]
    ap_dir = next((p for p in ap_candidates if (p / "train" / "train.csv").exists() or (p / "train.csv").exists()), None)

    paw_candidates = [
        Path("/kaggle/input/competitions/petfinder-ai-fur-good/petfinder-pawpularity-score"),
        Path("/kaggle/input/petfinder-ai-fur-good/petfinder-pawpularity-score"),
        Path("/kaggle/input/petfinder-pawpularity-score"),
        Path("/kaggle/input/competitions/petfinder-pawpularity-score"),
        env_data / "petfinder-pawpularity-score",
    ]
    paw_dir = next((p for p in paw_candidates if (p / "train.csv").exists()), None)

    work_root = Path("/kaggle/working/furfund_work") if Path("/kaggle/working").exists() else (cwd / "_nb_work")
    if MODE == "full_train":
        work_root.mkdir(parents=True, exist_ok=True)

    release_candidates = [
        Path(os.environ["FURFUND_ARTIFACTS_DIR"]) if os.environ.get("FURFUND_ARTIFACTS_DIR") else None,
        (repo_root / "artifacts" / "release") if repo_root else None,
        work_root / "repo_stage" / "artifacts" / "release",
    ]
    if repo_root is not None:
        release_candidates.append(Path(r"D:\\kaggle-petfinder-ai-fur-good\\artifacts\\release"))
    release_dir = next((p for p in release_candidates if p and (p / "manifest.json").exists()), None)

    ml_work_candidates = [
        Path(os.environ["FURFUND_ML_WORK_DIR"]) if os.environ.get("FURFUND_ML_WORK_DIR") else None,
        (repo_root / ".local" / "ml_work") if repo_root else None,
        work_root / "repo_stage" / ".local" / "ml_work",
    ]
    if repo_root is not None:
        ml_work_candidates.append(Path(r"D:\\kaggle-petfinder-ai-fur-good\\.local\\ml_work"))
    ml_work_dir = next((p for p in ml_work_candidates if p and (p / "oof_full.parquet").exists()), None)

    return {
        "repo_root": repo_root,
        "data_root": ap_dir.parent if (ap_dir and ap_dir.name == "petfinder-adoption-prediction") else ap_dir,
        "ap_dir": ap_dir,
        "paw_dir": paw_dir,
        "work_root": work_root,
        "release_dir": release_dir,
        "ml_work_dir": ml_work_dir,
    }


def prepare_full_train_stage(
    repo_root: Path | None,
    work_root: Path,
    data_root: Path | None,
) -> tuple[Path, dict[str, str], Path, Path]:
    \"\"\"Validate repo training scripts exist, stage into writable dir, and configure child PYTHONPATH.\"\"\"
    required_scripts = (
        "src/ml/prep_vision_cache.py",
        "src/ml/train_pawpularity.py",
        "src/ml/export_vision_and_extract.py",
        "src/ml/train_triage.py",
    )
    if repo_root is None:
        raise FileNotFoundError(
            "MODE='full_train' requires the repository tree (src/ml/, eval/frozen_*.csv). "
            "Mount or clone the repo and set FURFUND_REPO_ROOT, or use MODE='fast_repro' for standalone competition-only execution."
        )
    missing = [rel for rel in required_scripts if not (repo_root / rel).is_file()]
    if missing:
        raise FileNotFoundError(f"MODE='full_train' missing required training scripts under {repo_root}: {missing}")

    stage_dir = work_root / "repo_stage"
    stage_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("src", "eval", "tools"):
        src_sub = repo_root / sub
        dst_sub = stage_dir / sub
        if src_sub.is_dir():
            shutil.copytree(src_sub, dst_sub, dirs_exist_ok=True)

    stage_ml_work = stage_dir / ".local" / "ml_work"
    stage_release = stage_dir / "artifacts" / "release"
    stage_ml_work.mkdir(parents=True, exist_ok=True)
    stage_release.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    py_entries = [str(stage_dir / "src"), str(stage_dir)]
    if env.get("PYTHONPATH"):
        py_entries.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_entries)
    if data_root is not None:
        env["PETFINDER_DATA_DIR"] = str(data_root)
    env["FURFUND_ARTIFACTS_DIR"] = str(stage_release)
    return stage_dir, env, stage_ml_work, stage_release


PATHS = resolve_paths()
print(f"Execution MODE={MODE} (FAST_KAGGLE_REPRO={FAST_KAGGLE_REPRO})")
for k, v in PATHS.items():
    print(f"  {k:>12}: {v}")
assert PATHS["ap_dir"] is not None, "PetFinder Adoption Prediction dataset not found. Mount Kaggle input or set PETFINDER_DATA_DIR."


# ---------------------------------------------------------------------------
# Strict Fail-Closed Inline Evaluation Gates (100% parity with eval/eval_gate.py)
# ---------------------------------------------------------------------------
PAWPULARITY_DIAG_COLS = [
    "Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
    "Group", "Collage", "Human", "Occlusion", "Info", "Blur",
]


def derangement_indices(n: int, seed: int = 2026) -> list[int]:
    if n < 2:
        raise ValueError("SwapGuard requires at least 2 items.")
    rng = random.Random(seed)
    idx = list(range(n))
    for _ in range(100):
        rng.shuffle(idx)
        if all(idx[i] != i for i in range(n)):
            return idx
    return [(i + 1) % n for i in range(n)]


def get_within_fold_derangement(folds: np.ndarray, seed: int = 2026) -> np.ndarray:
    folds_arr = np.asarray(folds)
    perm = np.arange(len(folds_arr), dtype=int)
    for f in sorted(set(folds_arr.tolist())):
        idx = np.where(folds_arr == f)[0]
        local_perm = derangement_indices(len(idx), seed=seed + int(f) * 31)
        perm[idx] = idx[local_perm]
    if not np.all(perm != np.arange(len(folds_arr))) or not np.all(folds_arr[perm] == folds_arr):
        raise ValueError("Invalid within-fold derangement.")
    return perm


def _assert_finite_probs(arr: Any, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"Non-finite values in '{name}' (fail-closed).")
    if float(a.min()) < -1e-6 or float(a.max()) > 1.0 + 1e-6:
        raise ValueError(f"Probabilities in '{name}' out of [0, 1]: [{a.min()}, {a.max()}] (fail-closed).")
    return a


def _assert_speed_classes(arr: Any, name: str) -> np.ndarray:
    a = np.asarray(arr)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"Non-finite values in '{name}' (fail-closed).")
    vals = set(np.unique(a).tolist())
    if not vals.issubset({0, 1, 2, 3, 4}):
        raise ValueError(f"Invalid AdoptionSpeed classes in '{name}': {sorted(vals)} (fail-closed).")
    return a.astype(int)


def verify_rescuer_folds(folds_df: pd.DataFrame) -> dict[str, int]:
    \"\"\"Gate 1: Verify exact schema, 14,993 unique pets, exact 5 folds {0..4}, and 0 RescuerID overlap.\"\"\"
    req = {"PetID", "RescuerID", "AdoptionSpeed", "is_long_stay", "fold"}
    missing = req - set(folds_df.columns)
    if missing:
        raise ValueError(f"Frozen folds missing columns: {sorted(missing)}")
    if len(folds_df) != 14993:
        raise ValueError(f"Expected 14,993 rows in rescuer folds, got {len(folds_df)} (fail-closed).")
    if folds_df["PetID"].duplicated().any():
        raise ValueError("Duplicate PetID detected in rescuer folds (fail-closed).")
    unique_folds = {int(x) for x in folds_df["fold"].unique().tolist()}
    if unique_folds != {0, 1, 2, 3, 4}:
        raise ValueError(f"Expected exact 5 folds {{0, 1, 2, 3, 4}}, got {sorted(unique_folds)} (fail-closed).")
    leaked = folds_df.groupby("RescuerID")["fold"].nunique()
    n_leaked = int((leaked > 1).sum())
    if n_leaked > 0:
        raise ValueError(f"RescuerID leakage detected: {n_leaked} rescuers span multiple folds (fail-closed).")
    return {
        "n_pets": int(len(folds_df)),
        "n_rescuers": int(folds_df["RescuerID"].nunique()),
        "n_folds": 5,
        "leaked_rescuers": 0,
    }


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (y_p >= lo) & (y_p <= hi if i == n_bins - 1 else y_p < hi)
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_t[m].mean()) - float(y_p[m].mean()))
    return float(ece)


def cluster_paired_bootstrap_ci(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    groups: np.ndarray,
    metric_fn: Callable[[Any, Any], float],
    n_boot: int = 300,
    seed: int = 2026,
) -> tuple[float, float, float]:
    order = np.argsort(groups, kind="mergesort")
    _, split_idx = np.unique(groups[order], return_index=True)
    clusters = np.split(order, split_idx[1:])
    n_c = len(clusters)
    point = float(metric_fn(y_true, pred_a) - metric_fn(y_true, pred_b))
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        idx = np.concatenate([clusters[c] for c in rng.integers(0, n_c, size=n_c)])
        if len(np.unique(y_true[idx])) < 2:
            continue
        deltas.append(float(metric_fn(y_true[idx], pred_a[idx]) - metric_fn(y_true[idx], pred_b[idx])))
    deltas.sort()
    return point, float(deltas[int(0.025 * len(deltas))]), float(deltas[min(len(deltas) - 1, int(0.975 * len(deltas)))])


def evaluate_petfinder_oof_inline(
    oof_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    immutable_oof_df: pd.DataFrame | None = None,
    swapguard_max_auc: float = 0.53,
    swapguard_max_qwk: float = 0.03,
    counterfactual_tol: float = 0.005,
    n_boot: int = 300,
) -> dict[str, Any]:
    \"\"\"Strict fail-closed PetFinder OOF gate matching eval/eval_gate.py:336-462.\"\"\"
    fold_audit = verify_rescuer_folds(folds_df)
    req_cols = {
        "PetID", "fold", "prob_long_stay", "pred_speed_class",
        "prob_long_stay_swapped", "pred_speed_class_swapped",
    }
    missing = req_cols - set(oof_df.columns)
    if missing:
        raise ValueError(f"OOF predictions missing required columns: {sorted(missing)}")

    oof = oof_df.copy()
    oof["PetID"] = oof["PetID"].astype(str)
    folds = folds_df.copy()
    folds["PetID"] = folds["PetID"].astype(str)

    if len(oof) != len(folds) or set(oof["PetID"]) != set(folds["PetID"]):
        raise ValueError(
            f"PetID mismatch vs frozen folds: oof={len(oof)} vs frozen={len(folds)} (fail-closed)."
        )

    merged = folds.merge(oof, on="PetID", suffixes=("_frozen", "_oof"), validate="one_to_one")
    if not (merged["fold_frozen"].astype(int) == merged["fold_oof"].astype(int)).all():
        raise ValueError("OOF fold assignments disagree with frozen rescuer folds (fail-closed).")

    p_ls = _assert_finite_probs(merged["prob_long_stay"], "prob_long_stay")
    p_sw = _assert_finite_probs(merged["prob_long_stay_swapped"], "prob_long_stay_swapped")
    c_spd = _assert_speed_classes(merged["pred_speed_class"], "pred_speed_class")
    c_sw = _assert_speed_classes(merged["pred_speed_class_swapped"], "pred_speed_class_swapped")

    y_bin = merged["is_long_stay"].to_numpy(dtype=int)
    y_spd = merged["AdoptionSpeed"].to_numpy(dtype=int)

    roc_auc = float(roc_auc_score(y_bin, p_ls))
    pr_auc = float(average_precision_score(y_bin, p_ls))
    brier = float(brier_score_loss(y_bin, p_ls))
    ece = compute_ece(y_bin, p_ls, n_bins=10)
    qwk = float(cohen_kappa_score(y_spd, c_spd, weights="quadratic"))

    swap_roc_auc = float(roc_auc_score(y_bin, p_sw))
    swap_qwk = float(cohen_kappa_score(y_spd, c_sw, weights="quadratic"))
    swap_pass = (abs(swap_roc_auc - 0.5) <= (swapguard_max_auc - 0.5)) and (abs(swap_qwk) <= swapguard_max_qwk)

    out: dict[str, Any] = {
        "fold_audit": fold_audit,
        "metrics": {
            "roc_auc": round(roc_auc, 5),
            "pr_auc": round(pr_auc, 5),
            "brier": round(brier, 5),
            "ece": round(ece, 5),
            "qwk": round(qwk, 5),
        },
        "gate2_swapguard": {
            "swap_roc_auc": round(swap_roc_auc, 5),
            "swap_qwk": round(swap_qwk, 5),
            "pass": bool(swap_pass),
        },
    }
    gate3_pass = True
    if immutable_oof_df is not None:
        imm = immutable_oof_df.copy()
        imm["PetID"] = imm["PetID"].astype(str)
        if len(imm) != len(folds) or set(imm["PetID"]) != set(folds["PetID"]):
            raise ValueError("Immutable baseline OOF PetIDs do not match frozen folds (fail-closed).")
        m_imm = merged[["PetID", "RescuerID"]].merge(
            imm[["PetID", "prob_long_stay", "pred_speed_class"]], on="PetID", validate="one_to_one"
        )
        p_imm = _assert_finite_probs(m_imm["prob_long_stay"], "immutable.prob_long_stay")
        c_imm = _assert_speed_classes(m_imm["pred_speed_class"], "immutable.pred_speed_class")
        imm_roc = float(roc_auc_score(y_bin, p_imm))
        imm_pr = float(average_precision_score(y_bin, p_imm))
        imm_qwk = float(cohen_kappa_score(y_spd, c_imm, weights="quadratic"))
        d_roc, lo_roc, hi_roc = cluster_paired_bootstrap_ci(
            y_bin, p_ls, p_imm, merged["RescuerID"].to_numpy(), roc_auc_score, n_boot=n_boot
        )
        d_pr, lo_pr, hi_pr = cluster_paired_bootstrap_ci(
            y_bin, p_ls, p_imm, merged["RescuerID"].to_numpy(), average_precision_score, n_boot=n_boot
        )
        if "prob_long_stay_mod_swapped" not in merged.columns:
            raise ValueError("Gate 3 requires 'prob_long_stay_mod_swapped' (fail-closed).")
        p_msw = _assert_finite_probs(merged["prob_long_stay_mod_swapped"], "prob_long_stay_mod_swapped")
        mod_swap_roc = float(roc_auc_score(y_bin, p_msw))
        gate3_pass = (roc_auc > imm_roc) and (mod_swap_roc <= imm_roc + counterfactual_tol)
        out["gate3_counterfactual_guard"] = {
            "immutable_roc_auc": round(imm_roc, 5),
            "immutable_pr_auc": round(imm_pr, 5),
            "immutable_qwk": round(imm_qwk, 5),
            "modifiable_lift_roc_auc": round(d_roc, 5),
            "modifiable_lift_roc_ci95": [round(lo_roc, 5), round(hi_roc, 5)],
            "modifiable_lift_pr_auc": round(d_pr, 5),
            "modifiable_lift_pr_ci95": [round(lo_pr, 5), round(hi_pr, 5)],
            "qwk_lift_unrounded": round(qwk - imm_qwk, 5),
            "mod_swapped_roc_auc": round(mod_swap_roc, 5),
            "pass": bool(gate3_pass),
        }
    out["all_gates_pass"] = bool(swap_pass and gate3_pass)
    return out


def evaluate_pawpularity_oof_inline(
    oof_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    swapguard_max_pearson: float = 0.04,
    swapguard_min_rmse: float = 20.0,
) -> dict[str, Any]:
    \"\"\"Strict fail-closed Pawpularity OOF gate matching eval/eval_gate.py:478-546.\"\"\"
    req_fold_cols = {"Id", "Pawpularity", "fold"}
    if req_fold_cols - set(folds_df.columns):
        raise ValueError(f"Pawpularity folds missing columns: {sorted(req_fold_cols - set(folds_df.columns))}")
    if len(folds_df) != 9912:
        raise ValueError(f"Expected 9,912 Pawpularity rows, got {len(folds_df)} (fail-closed).")
    if folds_df["Id"].duplicated().any():
        raise ValueError("Duplicate Id in Pawpularity folds (fail-closed).")
    if {int(x) for x in folds_df["fold"].unique().tolist()} != {0, 1, 2, 3, 4}:
        raise ValueError("Pawpularity folds must contain exact 5 folds {0, 1, 2, 3, 4} (fail-closed).")

    req_cols = {"Id", "fold", "pred_pawpularity", "pred_pawpularity_swapped"}
    missing = req_cols - set(oof_df.columns)
    if missing:
        raise ValueError(f"Pawpularity OOF missing required columns: {sorted(missing)}")

    oof = oof_df.copy()
    oof["Id"] = oof["Id"].astype(str)
    folds = folds_df.copy()
    folds["Id"] = folds["Id"].astype(str)

    if len(oof) != len(folds) or set(oof["Id"]) != set(folds["Id"]):
        raise ValueError(f"Id mismatch vs frozen Pawpularity folds: oof={len(oof)} vs frozen={len(folds)} (fail-closed).")

    merged = folds.merge(oof, on="Id", suffixes=("_frozen", "_oof"), validate="one_to_one")
    if not (merged["fold_frozen"].astype(int) == merged["fold_oof"].astype(int)).all():
        raise ValueError("Pawpularity OOF fold assignments disagree with frozen folds (fail-closed).")

    y_true = merged["Pawpularity"].to_numpy(dtype=float)
    y_pred = merged["pred_pawpularity"].to_numpy(dtype=float)
    y_swap = merged["pred_pawpularity_swapped"].to_numpy(dtype=float)
    if not (np.all(np.isfinite(y_pred)) and np.all(np.isfinite(y_swap))):
        raise ValueError("Non-finite Pawpularity prediction detected (fail-closed).")

    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    pearson_r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-9 else 0.0

    swap_rmse = float(root_mean_squared_error(y_true, y_swap))
    swap_r = float(np.corrcoef(y_true, y_swap)[0, 1]) if np.std(y_swap) > 1e-9 else 0.0
    swap_pass = (abs(swap_r) <= swapguard_max_pearson) and (swap_rmse >= swapguard_min_rmse)

    diag_aucs: dict[str, float] = {}
    for col in PAWPULARITY_DIAG_COLS:
        t_col, p_col = f"true_{col}", f"pred_{col}"
        if t_col in merged.columns and p_col in merged.columns:
            yt = merged[t_col].to_numpy(dtype=int)
            yp = merged[p_col].to_numpy(dtype=float)
            if len(np.unique(yt)) == 2 and np.all(np.isfinite(yp)):
                diag_aucs[col] = round(float(roc_auc_score(yt, yp)), 5)

    return {
        "n_images": int(len(merged)),
        "metrics": {
            "rmse": round(rmse, 5),
            "mae": round(mae, 5),
            "r2": round(r2, 5),
            "pearson_r": round(pearson_r, 5),
            "diag_mean_roc_auc": round(sum(diag_aucs.values()) / len(diag_aucs), 5) if diag_aucs else None,
            "diag_roc_auc": diag_aucs,
        },
        "gate2_swapguard": {
            "swap_rmse": round(swap_rmse, 5),
            "swap_pearson_r": round(swap_r, 5),
            "pass": bool(swap_pass),
        },
        "all_gates_pass": bool(swap_pass),
    }


print("[OK] Strict fail-closed inline evaluation gates initialized (100% parity with eval/eval_gate.py).")
"""
        )
    )

    # 3. Section 1 Markdown: Dual-Dataset EDA & Age-Sterilization Confounding
    cells.append(
        new_markdown_cell(
            """## 1. Dual-Dataset Observational EDA: Invisible Pet Funding Gap & Age–Sterilization Confounding
We examine `petfinder-adoption-prediction/train/train.csv` (`14,993` listings across `5,595` rescuers; `27.99%` overall 100+ day long-stay rate):
1. **Observational Photo-Count Disparity (`3.6×` gap)**: Listings with `0` photos show a **`62.46%`** long-stay rate versus **`17.43%`** for listings with `7+` photos. Because these compare distinct listings rather than a randomized trial, this is an **observational disparity**—not standalone causal proof—motivating constrained model-based counterfactual what-if estimates.
2. **Steepest High-Risk Cohorts**: Adults 13–36m (**`42.82%`**), adolescents 7–12m (**`42.61%`**), seriously injured pets (**`41.18%`**), litters of 5+ (**`37.92%`**), minor injuries (**`35.55%`**), and mixed-breed dogs (**`34.22%`**).
3. **Age & Possible Shelter-Duration Confounding**: Globally, `Sterilized == Yes` listings show `41.63%` long-stay risk versus `21.40%` for `Sterilized == No` (`mean Age = 22.5m` vs. `6.0m`; all `0–3m` pets average **`18.46%`**, while unsterilized `0–3m` pets average **`15.96%`**). Sterilized listings show higher long-stay rates across **all five age strata** (which may reflect intake age and prior shelter duration rather than a strict reversal). Locking all **23 biological/clinical traits** prevents naive observational models from recommending against sterilization.
"""
        )
    )

    # 4. EDA Code Cell
    cells.append(
        new_code_cell(
            """ap_dir = PATHS["ap_dir"]
train_csv = (ap_dir / "train" / "train.csv") if (ap_dir / "train" / "train.csv").exists() else (ap_dir / "train.csv")
df = pd.read_csv(train_csv)
df["is_long_stay"] = (df["AdoptionSpeed"] == 4).astype(int)

print(
    f"Adoption catalog: {len(df):,} pets | {df['RescuerID'].nunique():,} unique rescuers | "
    f"long-stay rate = {df['is_long_stay'].mean()*100:.2f}% | all 0-3m pets = {df.loc[df['Age']<=3, 'is_long_stay'].mean()*100:.2f}%"
)

# 1A. PhotoAmt observational disparity
photo_bins = [
    ("0 photos", df["PhotoAmt"] == 0),
    ("1 photo", df["PhotoAmt"] == 1),
    ("2-3 photos", df["PhotoAmt"].between(2, 3)),
    ("4-6 photos", df["PhotoAmt"].between(4, 6)),
    ("7+ photos", df["PhotoAmt"] >= 7),
]
photo_summary = pd.DataFrame(
    [
        {"Photo Bucket": lbl, "Pets": int(m.sum()), "Long-Stay Rate (%)": round(df.loc[m, "is_long_stay"].mean() * 100.0, 2)}
        for lbl, m in photo_bins
    ]
)
print("\\n--- Observational PhotoAmt Disparity (62.46% vs 17.43%, 3.6x gap) ---")
print(photo_summary.to_string(index=False))

# 1B. High-risk cohorts
cohorts = [
    ("Adult (13-36m)", df["Age"].between(13, 36)),
    ("Adolescent (7-12m)", df["Age"].between(7, 12)),
    ("Serious Injury (Health=3)", df["Health"] == 3),
    ("Large Litter (Quantity>=5)", df["Quantity"] >= 5),
    ("Minor Injury (Health=2)", df["Health"] == 2),
    ("Mixed-Breed Dog (Breed1=307)", (df["Type"] == 1) & (df["Breed1"] == 307)),
    ("All 0-3m Pets", df["Age"] <= 3),
    ("Overall Catalog", pd.Series(True, index=df.index)),
]
cohort_df = pd.DataFrame(
    [
        {"Cohort": lbl, "Pets": int(m.sum()), "Long-Stay Rate (%)": round(df.loc[m, "is_long_stay"].mean() * 100.0, 2)}
        for lbl, m in cohorts
    ]
)
print("\\n--- High-Risk Invisible Pet Cohorts ---")
print(cohort_df.to_string(index=False))

# 1C. Age & Possible Shelter-Duration Confounding Table
df["age_grp"] = pd.cut(df["Age"], bins=[-1, 3, 6, 12, 36, 999], labels=["0-3m", "4-6m", "7-12m", "13-36m", "37m+"])
raw_steril = (
    df.groupby("Sterilized")
    .agg(pets=("is_long_stay", "size"), mean_age_mo=("Age", "mean"), long_stay_pct=("is_long_stay", lambda s: s.mean() * 100.0))
    .round(2)
)
raw_steril.index = raw_steril.index.map({1: "1: Yes (Sterilized)", 2: "2: No", 3: "3: Not Sure"})
print("\\n--- Raw Sterilization Rates (Age & Possible Shelter-Duration Confounded) ---")
print(raw_steril)

strat = (df.pivot_table(index="age_grp", columns="Sterilized", values="is_long_stay", aggfunc="mean", observed=False) * 100.0).round(2)
strat.columns = ["Yes (%)", "No (%)", "NotSure (%)"]
print("\\n--- Age-Stratified Long-Stay Rate (%) by Sterilization Status (Higher in all 5 strata) ---")
print(strat)

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), facecolor="#FAF7F2")
axes[0].bar(photo_summary["Photo Bucket"], photo_summary["Long-Stay Rate (%)"], color=["#B83227", "#C85A32", "#C97A16", "#4F8A6E", "#1F6F54"])
axes[0].set_title("Observational PhotoAmt Gap: 62.46% vs 17.43% (3.6x)", fontweight="bold")
axes[0].set_ylabel("Long-Stay Rate (%)")
axes[0].grid(axis="y", linestyle="--", alpha=0.5)

x = np.arange(len(strat))
w = 0.26
axes[1].bar(x - w, strat["No (%)"], width=w, color="#1F6F54", label="Not Sterilized (mean 6.0m)")
axes[1].bar(x, strat["Yes (%)"], width=w, color="#C85A32", label="Sterilized (mean 22.5m)")
axes[1].bar(x + w, strat["NotSure (%)"], width=w, color="#B83227", label="Not Sure (mean 14.9m)")
axes[1].set_xticks(x)
axes[1].set_xticklabels(strat.index)
axes[1].set_title("Age-Stratified Sterilization Rates Across All 5 Strata", fontweight="bold")
axes[1].set_ylabel("Long-Stay Rate (%)")
axes[1].legend(fontsize=8)
axes[1].grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
plt.close(fig)
"""
        )
    )

    # 5. Section 2: Frozen Zero-Leakage Splits (Line-Ending Safe + Exact SHA256 Assertion!)
    cells.append(
        new_markdown_cell(
            """## 2. Frozen Zero-Leakage Validation Splits (`RescuerID` GroupKFold + Pawpularity SKF)
Random row-level CV leaks shelter camera setups and writing styles across train/validation splits. We enforce:
1. **Model #1 (`RescuerID` 5-Fold StratifiedGroupKFold)**: `14,993` pets, `5,595` unique rescuers, exact 5 folds `{0..4}`, **`0` overlapping rescuers**, LF-normalized SHA256 verified against `8a5d367ffaf68b47...`.
2. **Model #2 (Pawpularity 5-Fold StratifiedKFold)**: `9,912` shelter photos stratified by `Pawpularity` deciles, exact 5 folds `{0..4}`, LF-normalized SHA256 verified against `1ade0f64e360aabb...`.
"""
        )
    )

    # 6. Frozen Splits Code Cell
    cells.append(
        new_code_cell(
            """def sha256_normalized_text(path: Path) -> str:
    data = path.read_bytes().replace(b"\\r\\n", b"\\n")
    return hashlib.sha256(data).hexdigest()


def sha256_file_raw(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


frozen_rescuer_path = (PATHS["repo_root"] / "eval" / "frozen_rescuer_folds.csv") if PATHS["repo_root"] else None
if frozen_rescuer_path and frozen_rescuer_path.exists():
    lf_sha = sha256_normalized_text(frozen_rescuer_path)
    if lf_sha != EXPECTED_RESCUER_FOLDS_LF_SHA256:
        raise ValueError(f"Frozen rescuer fold SHA256 mismatch: {lf_sha} != {EXPECTED_RESCUER_FOLDS_LF_SHA256}")
    rescuer_folds = pd.read_csv(frozen_rescuer_path)
    print(f"[PASS] Loaded frozen_rescuer_folds.csv | verified LF-SHA256={lf_sha[:16]}...")
else:
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026)
    rescuer_folds = df[["PetID", "RescuerID", "AdoptionSpeed", "is_long_stay"]].copy()
    rescuer_folds["fold"] = -1
    for fold_idx, (_, va_idx) in enumerate(sgkf.split(df, df["AdoptionSpeed"], groups=df["RescuerID"])):
        rescuer_folds.iloc[va_idx, rescuer_folds.columns.get_loc("fold")] = fold_idx
    print("[PASS] Generated deterministic 5-fold RescuerID StratifiedGroupKFold (standalone mode)")

fold_audit = verify_rescuer_folds(rescuer_folds)
assert fold_audit["n_pets"] == 14993 and fold_audit["n_rescuers"] == 5595 and fold_audit["leaked_rescuers"] == 0
fold_rates = rescuer_folds.groupby("fold")["is_long_stay"].mean().round(4).to_dict()
print(f"[PASS] Gate 1 RescuerID Zero-Leakage Audit: {fold_audit} | per-fold long-stay rates={fold_rates}")

paw_folds = None
frozen_paw_path = (PATHS["repo_root"] / "eval" / "frozen_pawpularity_folds.csv") if PATHS["repo_root"] else None
if frozen_paw_path and frozen_paw_path.exists():
    paw_lf_sha = sha256_normalized_text(frozen_paw_path)
    if paw_lf_sha != EXPECTED_PAW_FOLDS_LF_SHA256:
        raise ValueError(f"Frozen pawpularity fold SHA256 mismatch: {paw_lf_sha} != {EXPECTED_PAW_FOLDS_LF_SHA256}")
    paw_folds = pd.read_csv(frozen_paw_path)
    print(f"[PASS] Loaded frozen_pawpularity_folds.csv ({len(paw_folds):,} images) | verified LF-SHA256={paw_lf_sha[:16]}...")
elif PATHS["paw_dir"] is not None:
    paw_raw = pd.read_csv(PATHS["paw_dir"] / "train.csv")
    bins = pd.qcut(paw_raw["Pawpularity"], q=10, labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    paw_folds = paw_raw[["Id", "Pawpularity"]].copy()
    paw_folds["fold"] = -1
    for fold_idx, (_, va_idx) in enumerate(skf.split(paw_raw, bins)):
        paw_folds.iloc[va_idx, paw_folds.columns.get_loc("fold")] = fold_idx
    print(f"[PASS] Generated deterministic 5-fold Pawpularity SKF ({len(paw_folds):,} images, standalone mode)")
"""
        )
    )

    # 7. Section 3: Model #2 (ViT-Tiny Apache-2.0 -> 5-Fold INT8 ONNX + Student)
    cells.append(
        new_markdown_cell(
            """## 3. Model #2: Multi-Task ViT-Tiny (`Apache-2.0`) -> INT8 ONNX Vision Scorer & `64-d` Twins
- **Full Release Training / Replay**: Fine-tunes `WinKawaks/vit-tiny-patch16-224` (`Apache-2.0`) on `petfinder-pawpularity-score` (`9,912` photos) emitting `pawpularity` `[B, 1]`, `diagnostics_logits` `[B, 12]`, and **`64-d`** L2-normalized `embedding` `[B, 64]` powering our `[5310, 64]` `twin_index.npz` (`5,310` elevated/high-risk pets with `prob_long_stay >= 30%`, including `2,905` exceeding the `>= 45%` urgent tier; `~2.4 ms` median lookup). Reported INT8 OOF metrics (**RMSE `18.82208`**, MAE `13.9838`, R² `0.16443`, `r = 0.43576`, 12-diag AUC **`0.87044`**, SwapGuard PASS `r = 0.00453`, `swap_rmse = 23.72443`) evaluate the **5 fold-quantized INT8 ONNX models** against the 5-fold FP32 reference (**RMSE `18.63939`**, `r = 0.44338`, 12-diag AUC **`0.87387`**, SwapGuard `r = 0.00381`), while the shipped **`5.901 MB`** `pawpularity_vision.onnx` is a separate full-data student trained with the same ViT-Tiny architecture and dynamic `QUInt8` quantization.
- **Standalone Competition-Only Run (`MODE="fast_repro"`, no repo OOF parquets)**: Trains a lightweight CPU 12-diagnostic tabular LightGBM baseline (`RMSE ~20.60`, no ViT-Tiny image fine-tuning) and verifies the strict inline Pawpularity SwapGuard gate end-to-end.
"""
        )
    )

    # 8. Model #2 Code Cell (Full train with strict staging & PYTHONPATH, OOF replay, OR standalone baseline)
    cells.append(
        new_code_cell(
            """import lightgbm as lgb

full_train_stage_dir = None
full_train_env = None

if MODE == "full_train":
    full_train_stage_dir, full_train_env, stage_ml_work, stage_release = prepare_full_train_stage(
        PATHS["repo_root"], PATHS["work_root"], PATHS["data_root"]
    )
    print(f"[FULL TRAIN] Staged repo into writable {full_train_stage_dir} (PYTHONPATH includes src/)")
    print("[FULL TRAIN] Step 1/3: Preparing 224x224 vision caches...")
    subprocess.run(
        [sys.executable, str(full_train_stage_dir / "src/ml/prep_vision_cache.py")],
        cwd=str(full_train_stage_dir), env=full_train_env, check=True,
    )
    print("[FULL TRAIN] Step 2/3: Training 5-fold ViT-Tiny + full-data student...")
    subprocess.run(
        [
            sys.executable, str(full_train_stage_dir / "src/ml/train_pawpularity.py"),
            "--epochs", "6", "--batch-size", "64", "--backbone-lr", "4e-5", "--head-lr", "6e-4",
        ],
        cwd=str(full_train_stage_dir), env=full_train_env, check=True,
    )
    print("[FULL TRAIN] Step 3/3: Exporting INT8 ONNX & extracting adoption features...")
    subprocess.run(
        [sys.executable, str(full_train_stage_dir / "src/ml/export_vision_and_extract.py")],
        cwd=str(full_train_stage_dir), env=full_train_env, check=True,
    )
    PATHS["ml_work_dir"] = stage_ml_work
    PATHS["release_dir"] = stage_release

ml_work = PATHS["ml_work_dir"]
if ml_work is not None and (ml_work / "oof_pawpularity_onnx.parquet").exists() and paw_folds is not None:
    oof_paw_onnx = pd.read_parquet(ml_work / "oof_pawpularity_onnx.parquet")
    oof_paw_pt = pd.read_parquet(ml_work / "oof_pawpularity_pytorch.parquet")

    res_onnx = evaluate_pawpularity_oof_inline(oof_paw_onnx, folds_df=paw_folds)
    res_pt = evaluate_pawpularity_oof_inline(oof_paw_pt, folds_df=paw_folds)
    assert res_onnx["all_gates_pass"] is True and res_pt["all_gates_pass"] is True

    m_ox, g_ox = res_onnx["metrics"], res_onnx["gate2_swapguard"]
    m_pt, g_pt = res_pt["metrics"], res_pt["gate2_swapguard"]
    print(
        f"[Release Replay: 5-Fold INT8 ONNX OOF] RMSE={m_ox['rmse']:.5f} | MAE={m_ox['mae']:.4f} | R2={m_ox['r2']:.5f} | "
        f"r={m_ox['pearson_r']:.5f} | 12-diag AUC={m_ox['diag_mean_roc_auc']:.5f} | "
        f"SwapGuard PASS (r={g_ox['swap_pearson_r']:.5f}, swap_rmse={g_ox['swap_rmse']:.5f})"
    )
    print(
        f"[Release Replay: 5-Fold FP32 Ref OOF]  RMSE={m_pt['rmse']:.5f} | r={m_pt['pearson_r']:.5f} | "
        f"12-diag AUC={m_pt['diag_mean_roc_auc']:.5f} | SwapGuard PASS (r={g_pt['swap_pearson_r']:.5f})"
    )
    diag_tbl = pd.DataFrame(
        [{"Diagnostic": k, "INT8 ONNX ROC-AUC": v, "FP32 Ref ROC-AUC": m_pt["diag_roc_auc"][k]} for k, v in m_ox["diag_roc_auc"].items()]
    ).sort_values("INT8 ONNX ROC-AUC", ascending=False)
    print("\\n--- 12-Diagnostic Photo Clinic OOF ROC-AUC ---")
    print(diag_tbl.to_string(index=False))
elif PATHS["paw_dir"] is not None and paw_folds is not None:
    # Standalone competition-only CPU verification: 12-diagnostic tabular LightGBM baseline + strict SwapGuard
    paw_full = pd.read_csv(PATHS["paw_dir"] / "train.csv").merge(paw_folds[["Id", "fold"]], on="Id")
    X_paw = paw_full[PAWPULARITY_DIAG_COLS].astype(np.float32).to_numpy()
    y_paw = paw_full["Pawpularity"].to_numpy(dtype=np.float32)
    f_paw = paw_full["fold"].to_numpy(dtype=int)
    perm_paw = get_within_fold_derangement(f_paw, seed=2026)

    pred_paw = np.zeros(len(paw_full), dtype=np.float64)
    pred_paw_sw = np.zeros(len(paw_full), dtype=np.float64)
    for f in range(5):
        tr, va = (f_paw != f), (f_paw == f)
        bst = lgb.train(
            {"objective": "regression", "learning_rate": 0.04, "num_leaves": 15, "min_child_samples": 40, "n_jobs": 4, "verbose": -1, "seed": 2026 + f},
            lgb.Dataset(X_paw[tr], label=y_paw[tr]),
            num_boost_round=120,
        )
        pred_paw[va] = bst.predict(X_paw[va])
        pred_paw_sw[va] = bst.predict(X_paw[perm_paw[va]])

    standalone_paw_oof = pd.DataFrame({
        "Id": paw_full["Id"].astype(str),
        "fold": f_paw,
        "pred_pawpularity": pred_paw,
        "pred_pawpularity_swapped": pred_paw_sw,
    })
    res_sa = evaluate_pawpularity_oof_inline(standalone_paw_oof, folds_df=paw_folds)
    assert res_sa["all_gates_pass"] is True, f"Standalone Pawpularity SwapGuard failed: {res_sa}"
    print(
        f"[Standalone CPU 12-Diag Baseline OOF (No ViT-Tiny)] RMSE={res_sa['metrics']['rmse']:.5f} | "
        f"r={res_sa['metrics']['pearson_r']:.5f} | SwapGuard PASS (r={res_sa['gate2_swapguard']['swap_pearson_r']:.5f}, "
        f"swap_rmse={res_sa['gate2_swapguard']['swap_rmse']:.5f})"
    )
    print("  (Full 18.82208 INT8 ONNX OOF replay/training requires repository src/ml/ + eval/frozen_*.csv + .local/ml_work/ on GPU.)")
else:
    print("[INFO] Optional Pawpularity dataset not mounted; proceeding directly to Model #1 Adoption Triage.")
"""
        )
    )

    # 9. Section 4: Model #1 (Full 23/87-Feat Release vs. Standalone 21/50-Feat Run)
    cells.append(
        new_markdown_cell(
            """## 4. Model #1: Monotone LightGBM Triage & 3-Gate Fail-Closed Audit
- **Full 23/87-Feature Multimodal Release (`furfund-ml-v1.1`)**: Uses 23 immutable traits + 64 modifiable listing/text/sentiment/ONNX/OpenCV features with **15 monotonic listing-quality constraints** (`Fee` intentionally unconstrained) and inner-fold Platt calibration (`ROC-AUC 0.77077`, `PR-AUC 0.55879`, `QWK 0.40331`, `Brier 0.16349`, `ECE 0.00905`, modifiable lift `+0.03724` ROC-AUC / `+0.04156` unrounded QWK; requires repository `src/ml/`, `eval/frozen_*.csv`, `artifacts/release/`, and `.local/ml_work/`).
- **Standalone Competition-Only Fast Run (when only Kaggle inputs are mounted)**: Trains `21`-feature immutable vs. `50`-feature tabular + fold-safe TF-IDF/SVD (`16` SVD dims, `9` monotonic constraints, no ViT-Tiny image or Google NLP JSON features) LightGBMs across all 5 `RescuerID` folds (`ROC-AUC ~0.748`) and verifies all 3 strict fail-closed gates (`Gate 1 Zero-Leakage`, `Gate 2 SwapGuard`, `Gate 3 CounterfactualGuard`).
"""
        )
    )

    # 10. Model #1 Code Cell
    cells.append(
        new_code_cell(
            """if MODE == "full_train":
    assert full_train_stage_dir is not None and full_train_env is not None
    print("[FULL TRAIN] Running 5-fold RescuerID LightGBM (23-feat immutable + 87-feat full multimodal + release export)...")
    subprocess.run(
        [sys.executable, str(full_train_stage_dir / "src/ml/train_triage.py"), "--mode", "all"],
        cwd=str(full_train_stage_dir), env=full_train_env, check=True,
    )
    PATHS["ml_work_dir"] = full_train_stage_dir / ".local" / "ml_work"
    PATHS["release_dir"] = full_train_stage_dir / "artifacts" / "release"

ml_work = PATHS["ml_work_dir"]
standalone_model_bundle = None

if ml_work is not None and (ml_work / "oof_full.parquet").exists() and (ml_work / "oof_immutable.parquet").exists():
    oof_full = pd.read_parquet(ml_work / "oof_full.parquet")
    oof_imm = pd.read_parquet(ml_work / "oof_immutable.parquet")

    gate_res = evaluate_petfinder_oof_inline(oof_full, folds_df=rescuer_folds, immutable_oof_df=oof_imm)
    assert gate_res["all_gates_pass"] is True, "Fail-closed eval_gate failed!"

    m = gate_res["metrics"]
    g2 = gate_res["gate2_swapguard"]
    g3 = gate_res["gate3_counterfactual_guard"]
    print(
        f"[Release Replay: 87-Feat Full OOF] ROC-AUC={m['roc_auc']:.5f} | PR-AUC={m['pr_auc']:.5f} | "
        f"QWK={m['qwk']:.5f} | Brier={m['brier']:.5f} | ECE={m['ece']:.5f}"
    )
    print(
        f"[Release Replay: 23-Feat Base OOF] ROC-AUC={g3['immutable_roc_auc']:.5f} | "
        f"PR-AUC={g3['immutable_pr_auc']:.5f} | QWK={g3['immutable_qwk']:.5f}"
    )
    print(
        f"[Modifiable Lift]                  +{g3['modifiable_lift_roc_auc']:.5f} ROC-AUC "
        f"(95% CI {g3['modifiable_lift_roc_ci95']}) | +{g3['modifiable_lift_pr_auc']:.5f} PR-AUC "
        f"(95% CI {g3['modifiable_lift_pr_ci95']}) | +{g3['qwk_lift_unrounded']:.5f} QWK"
    )
    print(
        f"[Gate 2 SwapGuard]                 PASS | swap_roc_auc={g2['swap_roc_auc']:.5f} in [0.47, 0.53] | "
        f"abs(swap_qwk)={abs(g2['swap_qwk']):.5f} <= 0.03"
    )
    print(
        f"[Gate 3 Counterfactual]            PASS | mod_swapped_roc_auc={g3['mod_swapped_roc_auc']:.5f} "
        f"<= {g3['immutable_roc_auc']:.5f} + 0.005"
    )
else:
    print("[Standalone Competition-Only Mode] Training 21-feat Immutable vs. 50-feat Tabular+TF-IDF/SVD (16 SVD dims, 9 monotone constraints) + 3 Strict Gates...")
    MEDICAL_RE = re.compile(r"\\b(vaccinat\\w*|vaksin\\w*|deworm\\w*|spay\\w*|neuter\\w*|steriliz\\w*|vet\\b|healthy|sihat)\\b", re.I)
    PERSONALITY_RE = re.compile(r"\\b(friendly|manja|playful|aktif|gentle|baik|sweet|affectionate|smart|loyal|calm)\\b", re.I)
    CTA_RE = re.compile(r"\\b(whatsapp|wasap|call|sms|pm\\b|contact|hubungi|adopt\\w*|foster\\w*|selangor|kl\\b|penang|johor)\\b", re.I)

    def build_standalone_base(frame: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=frame.index)
        age = frame["Age"].fillna(6).clip(0, 300).astype(float)
        out["Type"] = frame["Type"].astype(float)
        out["Age"] = age
        out["age_log1p"] = np.log1p(age)
        out["age_bucket"] = pd.cut(age, bins=[-1, 3, 6, 12, 36, 999], labels=[0, 1, 2, 3, 4]).astype(float)
        out["Breed1"] = frame["Breed1"].astype(float)
        out["Breed2"] = frame["Breed2"].astype(float)
        out["is_mixed_breed"] = ((frame["Breed1"] == 307) | (frame["Breed2"] > 0)).astype(float)
        out["Gender"] = frame["Gender"].astype(float)
        out["Color1"] = frame["Color1"].astype(float)
        out["Color2"] = frame["Color2"].astype(float)
        out["Color3"] = frame["Color3"].astype(float)
        out["num_colors"] = ((frame["Color1"] > 0).astype(int) + (frame["Color2"] > 0).astype(int) + (frame["Color3"] > 0).astype(int)).astype(float)
        out["MaturitySize"] = frame["MaturitySize"].astype(float)
        out["FurLength"] = frame["FurLength"].astype(float)
        out["Vaccinated"] = frame["Vaccinated"].astype(float)
        out["Dewormed"] = frame["Dewormed"].astype(float)
        out["Sterilized"] = frame["Sterilized"].astype(float)
        out["Health"] = frame["Health"].astype(float)
        out["Quantity"] = frame["Quantity"].clip(1, 20).astype(float)
        out["is_litter"] = (frame["Quantity"] > 1).astype(float)
        out["State"] = frame["State"].astype(float)

        photo = frame["PhotoAmt"].fillna(0).clip(0, 30).astype(float)
        out["PhotoAmt"] = photo
        out["has_photo"] = (photo > 0).astype(float)
        out["VideoAmt"] = frame["VideoAmt"].fillna(0).clip(0, 10).astype(float)
        out["has_name"] = frame["Name"].fillna("").astype(str).str.strip().str.len().ge(2).astype(float)
        fee = frame["Fee"].fillna(0).clip(0, 5000).astype(float)
        out["Fee"] = fee
        out["has_fee"] = (fee > 0).astype(float)
        out["fee_log1p"] = np.log1p(fee)
        out["medical_info_unknown_count"] = (
            (frame["Vaccinated"] == 3).astype(int) + (frame["Dewormed"] == 3).astype(int) + (frame["Sterilized"] == 3).astype(int)
        ).astype(float)
        desc = frame["Description"].fillna("").astype(str)
        out["desc_len"] = desc.str.len().astype(float)
        out["desc_word_count"] = desc.str.split().str.len().astype(float)
        out["desc_has_medical_clarity"] = desc.str.contains(MEDICAL_RE).astype(float)
        out["desc_has_personality_story"] = desc.str.contains(PERSONALITY_RE).astype(float)
        out["desc_has_adoption_cta"] = desc.str.contains(CTA_RE).astype(float)
        return out

    base_feats = build_standalone_base(df)
    imm_cols = [
        "Type", "Age", "age_log1p", "age_bucket", "Breed1", "Breed2", "is_mixed_breed",
        "Gender", "Color1", "Color2", "Color3", "num_colors", "MaturitySize", "FurLength",
        "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "is_litter", "State",
    ]
    mod_base_cols = [c for c in base_feats.columns if c not in imm_cols]
    svd_cols = [f"text_svd_{i}" for i in range(16)]
    full_cols = imm_cols + mod_base_cols + svd_cols
    monotone_map = {
        "PhotoAmt": -1, "has_photo": -1, "has_name": -1, "medical_info_unknown_count": 1,
        "desc_len": -1, "desc_word_count": -1, "desc_has_medical_clarity": -1,
        "desc_has_personality_story": -1, "desc_has_adoption_cta": -1,
    }
    mc_full = [monotone_map.get(c, 0) for c in full_cols]

    f_arr = rescuer_folds["fold"].to_numpy(dtype=int)
    y_bin = df["is_long_stay"].to_numpy(dtype=int)
    y_spd = df["AdoptionSpeed"].to_numpy(dtype=int)
    descs = df["Description"].fillna("").astype(str).tolist()

    oof_imm_p = np.zeros(len(df)); oof_imm_sw = np.zeros(len(df))
    oof_imm_c = np.zeros(len(df), dtype=int); oof_imm_csw = np.zeros(len(df), dtype=int)
    oof_full_p = np.zeros(len(df)); oof_full_sw = np.zeros(len(df)); oof_full_msw = np.zeros(len(df))
    oof_full_c = np.zeros(len(df), dtype=int); oof_full_csw = np.zeros(len(df), dtype=int)

    def _fit_platt_and_apply(raw_tr, y_tr, raw_va):
        lr = LogisticRegression(C=10.0, max_iter=300).fit(raw_tr.reshape(-1, 1), y_tr)
        c, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return 1.0 / (1.0 + np.exp(-np.clip(c * raw_va + b, -30, 30))), (c, b)

    def _apply_cutoffs(arr, cutoffs):
        out = np.zeros(len(arr), dtype=int)
        for k, t in enumerate(cutoffs, start=1):
            out[arr >= t] = k
        return out

    last_bst = None; last_cal = (1.0, 0.0); last_X_all = None
    for f in range(5):
        tr = f_arr != f; va = f_arr == f
        tr_idx = np.where(tr)[0]; va_idx = np.where(va)[0]
        vec = TfidfVectorizer(max_features=2000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
        X_tf_tr = vec.fit_transform([descs[i] for i in tr_idx])
        X_tf_va = vec.transform([descs[i] for i in va_idx])
        svd = TruncatedSVD(n_components=16, random_state=2026 + f)
        S_tr = svd.fit_transform(X_tf_tr).astype(np.float32)
        S_va = svd.transform(X_tf_va).astype(np.float32)

        X_tr_df = pd.concat([base_feats.iloc[tr_idx].reset_index(drop=True), pd.DataFrame(S_tr, columns=svd_cols)], axis=1)
        X_va_df = pd.concat([base_feats.iloc[va_idx].reset_index(drop=True), pd.DataFrame(S_va, columns=svd_cols)], axis=1)

        local_perm = derangement_indices(len(va_idx), seed=2026 + f * 31)
        X_va_sw = X_va_df.iloc[local_perm].reset_index(drop=True)
        X_va_msw = X_va_df.copy()
        for mc in mod_base_cols + svd_cols:
            X_va_msw[mc] = X_va_sw[mc].to_numpy()

        in_f = (f + 1) % 5
        in_tr = f_arr[tr_idx] != in_f; in_va = ~in_tr
        p_base = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 45, "subsample": 0.8, "colsample_bytree": 0.75, "n_jobs": 4, "verbose": -1, "seed": 2026 + f}
        p_reg = {**p_base, "objective": "regression"}

        b_imm_in = lgb.train(p_base, lgb.Dataset(X_tr_df.loc[in_tr, imm_cols], label=y_bin[tr_idx][in_tr]), num_boost_round=120)
        b_imm = lgb.train(p_base, lgb.Dataset(X_tr_df[imm_cols], label=y_bin[tr_idx]), num_boost_round=120)
        r_imm_in = b_imm_in.predict(X_tr_df.loc[in_va, imm_cols], raw_score=True)
        oof_imm_p[va_idx], (ci, bi) = _fit_platt_and_apply(r_imm_in, y_bin[tr_idx][in_va], b_imm.predict(X_va_df[imm_cols], raw_score=True))
        oof_imm_sw[va_idx] = 1.0 / (1.0 + np.exp(-np.clip(ci * b_imm.predict(X_va_sw[imm_cols], raw_score=True) + bi, -30, 30)))
        br_imm = lgb.train(p_reg, lgb.Dataset(X_tr_df[imm_cols], label=y_spd[tr_idx]), num_boost_round=120)
        qs = np.cumsum(np.bincount(y_spd[tr_idx], minlength=5) / len(tr_idx))[:4]
        cuts_i = np.quantile(br_imm.predict(X_tr_df[imm_cols]), qs)
        oof_imm_c[va_idx] = _apply_cutoffs(br_imm.predict(X_va_df[imm_cols]), cuts_i)
        oof_imm_csw[va_idx] = _apply_cutoffs(br_imm.predict(X_va_sw[imm_cols]), cuts_i)

        p_full = {**p_base, "monotone_constraints": mc_full, "monotone_constraints_method": "advanced"}
        p_full_reg = {**p_reg, "monotone_constraints": mc_full, "monotone_constraints_method": "advanced"}
        b_f_in = lgb.train(p_full, lgb.Dataset(X_tr_df.loc[in_tr, full_cols], label=y_bin[tr_idx][in_tr]), num_boost_round=140)
        b_f = lgb.train(p_full, lgb.Dataset(X_tr_df[full_cols], label=y_bin[tr_idx]), num_boost_round=140)
        r_f_in = b_f_in.predict(X_tr_df.loc[in_va, full_cols], raw_score=True)
        oof_full_p[va_idx], (cf, bf) = _fit_platt_and_apply(r_f_in, y_bin[tr_idx][in_va], b_f.predict(X_va_df[full_cols], raw_score=True))
        oof_full_sw[va_idx] = 1.0 / (1.0 + np.exp(-np.clip(cf * b_f.predict(X_va_sw[full_cols], raw_score=True) + bf, -30, 30)))
        oof_full_msw[va_idx] = 1.0 / (1.0 + np.exp(-np.clip(cf * b_f.predict(X_va_msw[full_cols], raw_score=True) + bf, -30, 30)))
        br_f = lgb.train(p_full_reg, lgb.Dataset(X_tr_df[full_cols], label=y_spd[tr_idx]), num_boost_round=140)
        cuts_f = np.quantile(br_f.predict(X_tr_df[full_cols]), qs)
        oof_full_c[va_idx] = _apply_cutoffs(br_f.predict(X_va_df[full_cols]), cuts_f)
        oof_full_csw[va_idx] = _apply_cutoffs(br_f.predict(X_va_sw[full_cols]), cuts_f)
        if f == 0:
            last_bst, last_cal = b_f, (cf, bf)
            last_X_all = (X_va_df, va_idx, full_cols, set(imm_cols))

    sa_imm_oof = pd.DataFrame({
        "PetID": df["PetID"].astype(str), "fold": f_arr,
        "prob_long_stay": oof_imm_p, "pred_speed_class": oof_imm_c,
        "prob_long_stay_swapped": oof_imm_sw, "pred_speed_class_swapped": oof_imm_csw,
    })
    sa_full_oof = pd.DataFrame({
        "PetID": df["PetID"].astype(str), "fold": f_arr,
        "prob_long_stay": oof_full_p, "pred_speed_class": oof_full_c,
        "prob_long_stay_swapped": oof_full_sw, "pred_speed_class_swapped": oof_full_csw,
        "prob_long_stay_mod_swapped": oof_full_msw,
    })
    sa_gate = evaluate_petfinder_oof_inline(sa_full_oof, folds_df=rescuer_folds, immutable_oof_df=sa_imm_oof)
    assert sa_gate["all_gates_pass"] is True, f"Standalone 3-gate check failed: {sa_gate}"
    m, g2, g3 = sa_gate["metrics"], sa_gate["gate2_swapguard"], sa_gate["gate3_counterfactual_guard"]
    print(f"[Standalone 21/50-Feat LightGBM (No Vision/Google NLP)] ROC-AUC={m['roc_auc']:.5f} | PR-AUC={m['pr_auc']:.5f} | QWK={m['qwk']:.5f} | ECE={m['ece']:.5f}")
    print(f"[Standalone Modifiable Lift]                             +{g3['modifiable_lift_roc_auc']:.5f} ROC-AUC CI95={g3['modifiable_lift_roc_ci95']}")
    print(f"[Standalone Gates 2 & 3]                                 SwapGuard PASS ({g2['swap_roc_auc']:.5f}) | CounterfactualGuard PASS ({g3['mod_swapped_roc_auc']:.5f})")
    standalone_model_bundle = {"booster": last_bst, "cal": last_cal, "val_pack": last_X_all}
"""
        )
    )

    # 11. Complete Feature TreeSHAP & Monotone Counterfactual Verification (ZERO zero-filling!)
    cells.append(
        new_code_cell(
            """# Verify exact C++ pred_contrib TreeSHAP & strict monotonicity using the COMPLETE feature vector (zero zero-filling!)
rel_dir = PATHS["release_dir"]
bench_fn = None

if rel_dir is not None and PATHS["repo_root"] is not None:
    if str(PATHS["repo_root"]) not in sys.path:
        sys.path.insert(0, str(PATHS["repo_root"]))
    if str(PATHS["repo_root"] / "src") not in sys.path:
        sys.path.insert(0, str(PATHS["repo_root"] / "src"))
    from webapp.backend.ml_engine import FurFundMLEngine

    web_eng = FurFundMLEngine(rel_dir, PATHS["data_root"] or PATHS["ap_dir"])
    assert web_eng.mode == "live_ml"

    pet_id = "1b89f5335"
    base_res = web_eng.score_pet({"pet_id": pet_id, "sim_photo_amt": 0})
    print(f"Top-6 Exact TreeSHAP Risk Drivers for PetID={pet_id} (Full 87-Feat Serving Engine, baseline={base_res['prob_long_stay']*100:.2f}%):")
    for item in base_res["shap_contributions"][:6]:
        print(f"  {item['feature']:<28} [{item['group']:<10}] shap={item['shap_value']:+.5f} (val={item['current_value']})")

    sweep_probs = [
        web_eng.score_pet({"pet_id": pet_id, "sim_photo_amt": p_amt})["counterfactual"]["simulated_prob"]
        for p_amt in range(8)
    ]
    diffs = np.diff(sweep_probs)
    assert np.all(diffs <= 1e-6), f"Monotonicity violation detected: {diffs}"
    print(
        f"\\n[PASS] Production 87-Feat Monotone Sweep on {pet_id} (PhotoAmt 0->7, 23 immutable traits locked): "
        f"{sweep_probs[0]*100:.2f}% -> {sweep_probs[-1]*100:.2f}% (0 inversions; model-based what-if, Fee intentionally unconstrained)"
    )
    bench_fn = lambda: web_eng.score_pet({"pet_id": pet_id, "sim_photo_amt": 0})
elif standalone_model_bundle is not None:
    bst = standalone_model_bundle["booster"]
    c_cal, b_cal = standalone_model_bundle["cal"]
    X_va_df, va_idx, full_cols, imm_set = standalone_model_bundle["val_pack"]
    zero_mask = X_va_df["PhotoAmt"] == 0
    pick_pos = int(np.where(zero_mask)[0][0]) if zero_mask.any() else 0
    pet_row = X_va_df.iloc[pick_pos].copy()
    pet_id = str(df.iloc[va_idx[pick_pos]]["PetID"])

    shap_vals = bst.predict(pet_row.to_numpy(dtype=np.float64).reshape(1, -1), pred_contrib=True)[0][:-1]
    top_idx = np.argsort(-np.abs(shap_vals))[:6]
    print(f"Top-6 Exact TreeSHAP Drivers for Standalone 50-Feat Val PetID={pet_id} (Complete Feature Vector):")
    for idx in top_idx:
        fn = full_cols[int(idx)]
        grp = "immutable" if fn in imm_set else "modifiable"
        print(f"  {fn:<28} [{grp:<10}] shap={shap_vals[int(idx)]:+.5f} (val={pet_row.iloc[int(idx)]:.2f})")

    sweep_probs = []
    for p_amt in range(8):
        r = pet_row.copy()
        r["PhotoAmt"] = float(p_amt)
        r["has_photo"] = 1.0 if p_amt > 0 else 0.0
        raw_m = float(bst.predict(r.to_numpy(dtype=np.float64).reshape(1, -1), raw_score=True)[0])
        sweep_probs.append(float(1.0 / (1.0 + np.exp(-np.clip(c_cal * raw_m + b_cal, -30, 30)))))
    assert np.all(np.diff(sweep_probs) <= 1e-6), "Monotonicity violation!"
    print(
        f"\\n[PASS] Standalone 50-Feat Monotone Sweep on {pet_id} (PhotoAmt 0->7): "
        f"{sweep_probs[0]*100:.2f}% -> {sweep_probs[-1]*100:.2f}% (0 inversions)"
    )
    vec_arr = pet_row.to_numpy(dtype=np.float64).reshape(1, -1)
    bench_fn = lambda: bst.predict(vec_arr, pred_contrib=True)
"""
        )
    )

    # 12. Section 5: Multi-Tier CPU Benchmarks, SHA256 Audit & Per-1,000-Active-User Economics
    cells.append(
        new_markdown_cell(
            """## 5. Multi-Tier CPU Benchmarks, Bundle Integrity & Per-1,000-Active-User Unit Economics
To keep shelter operations financially sustainable (and compete for the separate **`$5,000` Budget Deployment Award**), FurFund Studio runs all ML inference locally on CPU inside a single Docker container (`FastAPI + ONNX Runtime + LightGBM + SQLite WAL + React SPA`) with **zero GPU servers** and **zero per-request ML fees**:

- **Bundle Footprint**: **`12.396 MB`** total (`12.387 MB` across the 7 SHA256-verified model/index payloads + `manifest.json`), including the `5.901 MB` INT8 ONNX student (`64-d` embeddings) and `[5310, 64]` Shelter Twin index (`~2.4 ms` median lookup).
- **Honest Multi-Tier Measured Latency & RAM**:
  1. *Offline standalone CPU stages (`src/ml/inference.py`, workstation)*: **`3.54 ms`** p50 Triage+TreeSHAP and **`23.22 ms`** p50 single-pass ONNX+OpenCV+Twins (**`26.77 ms`** summed stage p50 / **`31.61 ms`** summed stage p95; **`226.5 MB`** RSS; excludes image auto-enhance & second pass).
  2. *Live FastAPI Workstation WebApp (Screenshots `02`/`04`)*: **`368.8 ms`** dual-pass Photo Clinic with auto-enhance; **`391.8 MB`** RSS.
  3. *Live Deployed Cloud VPS Container (`sf-us`, 1.0 vCPU / 1 GiB RAM Docker, `mode=live_ml`)*: **`46.58 ms`** p50 `POST /api/score/pet`, **`~1.26 s`** dual-pass `POST /api/score/photo` with auto-enhance & non-self twins (well within the `10 s` SLA), **`281.8 MB`** live container RSS.
- **Per-1,000-Active-User Cost, Payment Path & Demo Disclosure**:
  - **Hosting**: **`$6.00/mo`** per 1,000 active users on a 1 vCPU / 1 GiB DigitalOcean CPU VPS (`RM 26.70/mo` @ `4.45 MYR/USD`, `$0.00/req` local ML inference; optional Hugging Face Spaces Docker build).
  - **Payment & Break-Even Math**: Under Stripe Malaysia domestic card pricing (`3% + RM 1.00`), a `RM 25` deworming micro-gift nets **`RM 23.25`**, so **`2` gifts/month (`RM 46.50`)** cover the `RM 26.70/mo` server (under the UI's hypothetical `2.5%` local FPX default, each `RM 25` gift nets `RM 24.38`, also `2` gifts/month). By contrast, an illustrative cloud LLM wrapper serving `1,000` active users × `5` vision+copy calls/month (`5,000` calls @ `$0.036/call`) costs **`$180/mo` (`RM 801/mo`)**—a **96.7% hosting cost reduction**—and an illustrative `$75/mo` T4 GPU VM assumption costs `RM 333.75/mo`.
  - **Prototype Disclosure**: The hackathon demo's SQLite WAL ledger records **simulated pledges only** (no live money movement). Production PetFinder.my rollout replaces the pledge endpoint with verified **Stripe Malaysia / FPX / DuitNow / Billplz** webhook settlement directly into registered shelter accounts.
"""
        )
    )

    # 13. Bundle Integrity, Live Micro-Benchmark & Per-1,000-User Economics Table
    cells.append(
        new_code_cell(
            """if rel_dir is not None and (rel_dir / "manifest.json").exists():
    manifest = json.loads((rel_dir / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    payload_bytes = 0
    for fname, meta in manifest["files"].items():
        fpath = rel_dir / fname
        assert fpath.exists(), f"Missing release file: {fpath}"
        actual = sha256_file_raw(fpath)
        assert actual == meta["sha256"], f"SHA256 mismatch for {fname}"
        payload_bytes += fpath.stat().st_size
        rows.append({"Artifact": fname, "Size (MB)": round(meta["size_mb"], 4), "SHA256 Prefix": actual[:12], "Status": "VERIFIED"})

    payload_mb = round(payload_bytes / (1024 * 1024), 3)
    total_mb = round((payload_bytes + (rel_dir / "manifest.json").stat().st_size) / (1024 * 1024), 3)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\\n[PASS] All 7 payloads SHA256-verified ({payload_mb:.3f} MB payloads; {total_mb:.3f} MB incl. manifest.json)")

if bench_fn is not None:
    times_ms = []
    for _ in range(30):
        t0 = time.perf_counter()
        _ = bench_fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    print(
        f"[Live Kernel Check] Single-pet Triage+TreeSHAP p50={np.median(times_ms):.2f} ms "
        f"(Offline stage sum: 3.54 ms triage / 23.22 ms 1-pass ONNX+OpenCV+twins / 26.77 ms sum p50, 31.61 ms sum p95, 226.5 MB RSS; "
        f"Live sf-us 1-vCPU VPS: 46.58 ms triage, ~1.26 s dual-pass photo, 281.8 MB RSS)"
    )

# Transparent Per-1,000-Active-Users Cost & Payment Break-Even Table
vps_usd = 6.00
fx_myr = 4.45
vps_rm = round(vps_usd * fx_myr, 2)
stripe_net_rm = round(25.0 * (1.0 - 0.03) - 1.00, 2)  # Stripe MY domestic card: 3% + RM 1.00
fpx_net_rm = round(25.0 * (1.0 - 0.025), 2)            # Hypothetical UI FPX default: 2.5%

econ_df = pd.DataFrame([
    {
        "Architecture (per 1,000 active users/mo)": "FurFund Studio (1 GiB CPU VPS, $0/req ML)",
        "Monthly USD": "$6.00",
        "Monthly MYR (@4.45)": f"RM {vps_rm:.2f}",
        "Break-Even (Stripe MY 3%+RM1 -> RM23.25 net)": f"{int(np.ceil(vps_rm / stripe_net_rm))} gifts/mo",
        "Break-Even (Hypothetical FPX 2.5% -> RM24.38 net)": f"{int(np.ceil(vps_rm / fpx_net_rm))} gifts/mo",
    },
    {
        "Architecture (per 1,000 active users/mo)": "Illustrative $75/mo T4 GPU VM (assumed)",
        "Monthly USD": "$75.00",
        "Monthly MYR (@4.45)": "RM 333.75",
        "Break-Even (Stripe MY 3%+RM1 -> RM23.25 net)": f"{int(np.ceil(333.75 / stripe_net_rm))} gifts/mo",
        "Break-Even (Hypothetical FPX 2.5% -> RM24.38 net)": f"{int(np.ceil(333.75 / fpx_net_rm))} gifts/mo",
    },
    {
        "Architecture (per 1,000 active users/mo)": "Illustrative Cloud LLM Wrapper (1k users x 5 calls @ $0.036)",
        "Monthly USD": "$180.00",
        "Monthly MYR (@4.45)": "RM 801.00",
        "Break-Even (Stripe MY 3%+RM1 -> RM23.25 net)": f"{int(np.ceil(801.00 / stripe_net_rm))} gifts/mo",
        "Break-Even (Hypothetical FPX 2.5% -> RM24.38 net)": f"{int(np.ceil(801.00 / fpx_net_rm))} gifts/mo",
    },
])
print("\\n--- Transparent Monthly Hosting & Break-Even Economics (per 1,000 Active Users) ---")
print(econ_df.to_string(index=False))
print("Note: Hackathon SQLite WAL ledger records simulated pledges; production rollout wires Stripe MY / FPX / DuitNow / Billplz webhooks.")
"""
        )
    )

    return cells


def main() -> int:
    nb = new_notebook(
        cells=build_cells(),
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
    )
    nbformat.validate(nb)
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_NB, "w", encoding="utf-8", newline="\n") as f:
        nbformat.write(nb, f)
    print(f"[notebook] wrote {OUT_NB} ({len(nb.cells)} cells, valid nbformat v4)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Protected evaluation gate with frozen RescuerID GroupKFold CV and Fail-Closed SwapGuard.

DO NOT modify this file inside research branches without explicit human approval.

Usage:
  # Template harness demo (kept for regression tests)
  python eval/eval_gate.py --demo honest
  python eval/eval_gate.py --demo shortcut

  # PetFinder Adoption Prediction OOF gate (Model #1)
  python eval/eval_gate.py --petfinder-oof artifacts/oof_full.parquet --immutable-oof artifacts/oof_immutable.parquet --json

  # PetFinder Pawpularity OOF gate (Model #2)
  python eval/eval_gate.py --pawpularity-oof artifacts/oof_pawpularity.parquet --json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from demo_pipeline import Candidate, MODELS, Query, make_synthetic_panel  # noqa: E402

FROZEN_RESCUER_FOLDS = ROOT / "eval" / "frozen_rescuer_folds.csv"
FROZEN_PAWPULARITY_FOLDS = ROOT / "eval" / "frozen_pawpularity_folds.csv"

PAWPULARITY_DIAG_COLS = [
    "Subject Focus",
    "Eyes",
    "Face",
    "Near",
    "Action",
    "Accessory",
    "Group",
    "Collage",
    "Human",
    "Occlusion",
    "Info",
    "Blur",
]


# ---------------------------------------------------------------------------
# Generic harness utilities (preserved for tests/test_harness.py compatibility)
# ---------------------------------------------------------------------------

def reciprocal_rank(scores: list[float], truths: list[bool], k: int = 25) -> float:
    if len(scores) != len(truths) or not scores:
        raise ValueError("Mismatched scores/truths length or empty candidate list.")
    for s in scores:
        if math.isnan(s) or math.isinf(s):
            raise ValueError("Non-finite prediction score detected (fail-closed).")
    order = sorted(range(len(scores)), key=lambda idx: (-scores[idx], idx))
    for rank_0, idx in enumerate(order[:k]):
        if truths[idx]:
            return 1.0 / (rank_0 + 1)
    return 0.0


def derangement_indices(n: int, seed: int = 2026) -> list[int]:
    """Generate a deterministic permutation where perm[i] != i for all i."""
    if n < 2:
        raise ValueError("SwapGuard requires at least 2 items.")
    rng = random.Random(seed)
    idx = list(range(n))
    for _ in range(100):
        rng.shuffle(idx)
        if all(idx[i] != i for i in range(n)):
            return idx
    return [(i + 1) % n for i in range(n)]


def paired_bootstrap_ci(
    a: list[float], b: list[float], n_boot: int = 1000, seed: int = 123
) -> tuple[float, float, float]:
    """Return (mean_delta, ci_low_95, ci_high_95) for a - b."""
    assert len(a) == len(b) and len(a) > 0
    diffs = [x - y for x, y in zip(a, b)]
    mean_d = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    n = len(diffs)
    boots = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return mean_d, lo, hi


def run_eval_with_swapguard(
    queries: list[Query],
    score_fn: Callable[[list[float], list[Candidate]], list[float]],
    swapguard_max: float,
    top_k: int = 25,
    swap_seed: int = 2026,
    baseline_rr: list[float] | None = None,
) -> dict[str, object]:
    """Evaluate normal MRR@K and SwapGuard (permuted-input) MRR@K."""
    normal_rrs: list[float] = []
    for q in queries:
        scores = score_fn(q.input_vec, q.candidates)
        rr = reciprocal_rank(scores, [c.is_truth for c in q.candidates], k=top_k)
        normal_rrs.append(rr)

    perm = derangement_indices(len(queries), seed=swap_seed)
    swap_rrs: list[float] = []
    for i, q in enumerate(queries):
        wrong_input = queries[perm[i]].input_vec
        scores = score_fn(wrong_input, q.candidates)
        rr = reciprocal_rank(scores, [c.is_truth for c in q.candidates], k=top_k)
        swap_rrs.append(rr)

    mrr = sum(normal_rrs) / len(normal_rrs)
    swap_mrr = sum(swap_rrs) / len(swap_rrs)
    m = len(queries[0].candidates)
    chance_mrr = sum(1.0 / r for r in range(1, min(m, top_k) + 1)) / m
    sg_pass = swap_mrr <= swapguard_max

    out: dict[str, object] = {
        "n_queries": len(queries),
        "n_candidates": m,
        "metric": f"mrr@{top_k}",
        "primary_value": round(mrr, 5),
        "swapguard_value": round(swap_mrr, 5),
        "swapguard_max": round(swapguard_max, 5),
        "chance_mrr": round(chance_mrr, 5),
        "swapguard_pass": sg_pass,
        "per_query_rr": normal_rrs,
    }
    if baseline_rr is not None:
        mean_d, lo, hi = paired_bootstrap_ci(normal_rrs, baseline_rr)
        wins = sum(1 for x, y in zip(normal_rrs, baseline_rr) if x > y + 1e-12)
        losses = sum(1 for x, y in zip(normal_rrs, baseline_rr) if x < y - 1e-12)
        out["paired_delta"] = round(mean_d, 5)
        out["paired_ci95"] = [round(lo, 5), round(hi, 5)]
        out["wins_losses"] = f"{wins}:{losses}"
    return out


# ---------------------------------------------------------------------------
# PetFinder Frozen RescuerID GroupKFold & Dual-Dataset Anti-Shortcut Gates
# ---------------------------------------------------------------------------

def _load_table(path: str | Path):
    import pandas as pd

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Table not found: {p}")
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p)


def get_within_fold_derangement(folds, seed: int = 2026):
    """Return an index array `perm` where folds[perm[i]] == folds[i] and perm[i] != i."""
    import numpy as np

    folds_arr = np.asarray(folds)
    perm = np.arange(len(folds_arr), dtype=int)
    for f in sorted(set(folds_arr.tolist())):
        idx = np.where(folds_arr == f)[0]
        local_perm = derangement_indices(len(idx), seed=seed + int(f) * 31)
        perm[idx] = idx[local_perm]
    assert np.all(perm != np.arange(len(folds_arr))), "Derangement fixed point detected."
    assert np.all(folds_arr[perm] == folds_arr), "Within-fold derangement crossed folds."
    return perm


def verify_rescuer_folds(folds_df) -> dict[str, Any]:
    """Gate 1: Verify zero RescuerID overlap across folds and exact schema."""
    req = {"PetID", "RescuerID", "AdoptionSpeed", "is_long_stay", "fold"}
    missing = req - set(folds_df.columns)
    if missing:
        raise ValueError(f"Frozen folds missing columns: {sorted(missing)}")
    if folds_df["PetID"].duplicated().any():
        raise ValueError("Duplicate PetID detected in frozen folds.")
    rescuer_fold_counts = folds_df.groupby("RescuerID")["fold"].nunique()
    leaked = rescuer_fold_counts[rescuer_fold_counts > 1]
    if len(leaked) > 0:
        raise ValueError(f"RescuerID leakage detected across folds: {len(leaked)} rescuers overlap.")
    return {
        "n_pets": int(len(folds_df)),
        "n_rescuers": int(folds_df["RescuerID"].nunique()),
        "n_folds": int(folds_df["fold"].nunique()),
        "leaked_rescuers": 0,
    }


def compute_ece(y_true, y_prob, n_bins: int = 10) -> float:
    """Expected Calibration Error across equal-width probability bins."""
    import numpy as np

    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (y_p >= lo) & (y_p <= hi)
        else:
            mask = (y_p >= lo) & (y_p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_t[mask].mean()) - float(y_p[mask].mean()))
    return float(ece)


def cluster_paired_bootstrap_ci(
    y_true,
    pred_a,
    pred_b,
    groups,
    metric_fn: Callable[[Any, Any], float],
    n_boot: int = 300,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """Paired bootstrap CI clustered by RescuerID so correlated shelter listings stay grouped."""
    import numpy as np

    y_arr = np.asarray(y_true)
    a_arr = np.asarray(pred_a)
    b_arr = np.asarray(pred_b)
    g_arr = np.asarray(groups)

    # Map each unique group to its row indices
    order = np.argsort(g_arr, kind="mergesort")
    g_sorted = g_arr[order]
    _, split_idx = np.unique(g_sorted, return_index=True)
    cluster_indices = np.split(order, split_idx[1:])
    n_clusters = len(cluster_indices)

    point_delta = float(metric_fn(y_arr, a_arr) - metric_fn(y_arr, b_arr))
    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    for _ in range(n_boot):
        picked = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([cluster_indices[c] for c in picked])
        if len(np.unique(y_arr[idx])) < 2:
            continue
        deltas.append(float(metric_fn(y_arr[idx], a_arr[idx]) - metric_fn(y_arr[idx], b_arr[idx])))
    deltas.sort()
    if not deltas:
        return point_delta, point_delta, point_delta
    lo = deltas[int(0.025 * len(deltas))]
    hi = deltas[min(len(deltas) - 1, int(0.975 * len(deltas)))]
    return point_delta, float(lo), float(hi)


def _assert_finite_probs(arr, name: str) -> None:
    import numpy as np

    a = np.asarray(arr, dtype=float)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"Non-finite values in '{name}' (fail-closed).")
    if float(a.min()) < -1e-6 or float(a.max()) > 1.0 + 1e-6:
        raise ValueError(f"Probabilities in '{name}' out of [0, 1]: [{a.min()}, {a.max()}].")


def _assert_speed_classes(arr, name: str) -> None:
    import numpy as np

    a = np.asarray(arr)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"Non-finite values in '{name}' (fail-closed).")
    vals = set(np.unique(a).tolist())
    if not vals.issubset({0, 1, 2, 3, 4}):
        raise ValueError(f"Invalid AdoptionSpeed classes in '{name}': {sorted(vals)}")


def evaluate_petfinder_oof(
    oof_df,
    folds_df=None,
    immutable_oof_df=None,
    swapguard_max_auc: float = 0.53,
    swapguard_max_qwk: float = 0.03,
    counterfactual_tol: float = 0.005,
    n_boot: int = 300,
) -> dict[str, Any]:
    """Run all 3 fail-closed gates on PetFinder Adoption Prediction OOF predictions.

    Required columns in `oof_df`:
      - PetID, fold
      - prob_long_stay (calibrated P(AdoptionSpeed == 4) in [0, 1])
      - pred_speed_class (int in {0, 1, 2, 3, 4})
      - prob_long_stay_swapped (predicted on globally deranged input features)
      - pred_speed_class_swapped (predicted on globally deranged input features)

    Optional column for Gate 3 (CounterfactualGuard):
      - prob_long_stay_mod_swapped (predicted when ONLY modifiable features are deranged)
    """
    import numpy as np
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        cohen_kappa_score,
        roc_auc_score,
    )

    if folds_df is None:
        folds_df = _load_table(FROZEN_RESCUER_FOLDS)

    fold_audit = verify_rescuer_folds(folds_df)

    req_cols = {
        "PetID",
        "fold",
        "prob_long_stay",
        "pred_speed_class",
        "prob_long_stay_swapped",
        "pred_speed_class_swapped",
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
        raise ValueError("OOF fold assignments disagree with frozen_rescuer_folds.csv (fail-closed).")

    _assert_finite_probs(merged["prob_long_stay"], "prob_long_stay")
    _assert_finite_probs(merged["prob_long_stay_swapped"], "prob_long_stay_swapped")
    _assert_speed_classes(merged["pred_speed_class"], "pred_speed_class")
    _assert_speed_classes(merged["pred_speed_class_swapped"], "pred_speed_class_swapped")

    y_bin = merged["is_long_stay"].to_numpy(dtype=int)
    y_spd = merged["AdoptionSpeed"].to_numpy(dtype=int)
    p_ls = np.clip(merged["prob_long_stay"].to_numpy(dtype=float), 0.0, 1.0)
    c_spd = merged["pred_speed_class"].to_numpy(dtype=int)
    p_sw = np.clip(merged["prob_long_stay_swapped"].to_numpy(dtype=float), 0.0, 1.0)
    c_sw = merged["pred_speed_class_swapped"].to_numpy(dtype=int)
    f_arr = merged["fold_frozen"].to_numpy(dtype=int)

    roc_auc = float(roc_auc_score(y_bin, p_ls))
    pr_auc = float(average_precision_score(y_bin, p_ls))
    brier = float(brier_score_loss(y_bin, p_ls))
    ece = compute_ece(y_bin, p_ls, n_bins=10)
    qwk = float(cohen_kappa_score(y_spd, c_spd, weights="quadratic"))

    fold_metrics = []
    for f in sorted(set(f_arr.tolist())):
        m = f_arr == f
        fold_metrics.append(
            {
                "fold": int(f),
                "n": int(m.sum()),
                "roc_auc": round(float(roc_auc_score(y_bin[m], p_ls[m])), 5),
                "pr_auc": round(float(average_precision_score(y_bin[m], p_ls[m])), 5),
                "qwk": round(float(cohen_kappa_score(y_spd[m], c_spd[m], weights="quadratic")), 5),
            }
        )

    # Gate 2: Global Input-Permutation SwapGuard (symmetric around chance)
    swap_roc_auc = float(roc_auc_score(y_bin, p_sw))
    swap_qwk = float(cohen_kappa_score(y_spd, c_sw, weights="quadratic"))
    auc_margin = swapguard_max_auc - 0.5
    swapguard_pass = (abs(swap_roc_auc - 0.5) <= auc_margin) and (abs(swap_qwk) <= swapguard_max_qwk)

    out: dict[str, Any] = {
        "task": "petfinder_adoption_triage",
        "split": "frozen_rescuer_5fold_sgkf",
        "fold_audit": fold_audit,
        "gate1_integrity_pass": True,
        "metrics": {
            "roc_auc": round(roc_auc, 5),
            "pr_auc": round(pr_auc, 5),
            "brier": round(brier, 5),
            "ece": round(ece, 5),
            "qwk": round(qwk, 5),
        },
        "fold_metrics": fold_metrics,
        "gate2_swapguard": {
            "swap_roc_auc": round(swap_roc_auc, 5),
            "swapguard_max_auc": round(swapguard_max_auc, 5),
            "swap_qwk": round(swap_qwk, 5),
            "swapguard_max_qwk": round(swapguard_max_qwk, 5),
            "pass": bool(swapguard_pass),
        },
        "primary_metric": "roc_auc",
        "primary_value": round(roc_auc, 5),
        "swapguard_value": round(max(swap_roc_auc, 1.0 - swap_roc_auc), 5),
        "swapguard_max": round(swapguard_max_auc, 5),
        "swapguard_pass": bool(swapguard_pass),
    }

    # Gate 3: Modifiable-Feature CounterfactualGuard
    gate3_pass = True
    if immutable_oof_df is not None:
        imm = immutable_oof_df.copy()
        imm["PetID"] = imm["PetID"].astype(str)
        if len(imm) != len(folds) or set(imm["PetID"]) != set(folds["PetID"]):
            raise ValueError("Immutable baseline OOF PetIDs do not match frozen folds.")
        m_imm = merged[["PetID", "RescuerID", "is_long_stay", "AdoptionSpeed"]].merge(
            imm[["PetID", "prob_long_stay", "pred_speed_class"]],
            on="PetID",
            validate="one_to_one",
        )
        _assert_finite_probs(m_imm["prob_long_stay"], "immutable.prob_long_stay")
        p_imm = np.clip(m_imm["prob_long_stay"].to_numpy(dtype=float), 0.0, 1.0)
        imm_roc = float(roc_auc_score(y_bin, p_imm))
        imm_pr = float(average_precision_score(y_bin, p_imm))
        imm_qwk = float(
            cohen_kappa_score(y_spd, m_imm["pred_speed_class"].to_numpy(dtype=int), weights="quadratic")
        )

        d_roc, lo_roc, hi_roc = cluster_paired_bootstrap_ci(
            y_bin, p_ls, p_imm, merged["RescuerID"].to_numpy(), roc_auc_score, n_boot=n_boot
        )
        d_pr, lo_pr, hi_pr = cluster_paired_bootstrap_ci(
            y_bin, p_ls, p_imm, merged["RescuerID"].to_numpy(), average_precision_score, n_boot=n_boot
        )

        g3: dict[str, Any] = {
            "immutable_roc_auc": round(imm_roc, 5),
            "immutable_pr_auc": round(imm_pr, 5),
            "immutable_qwk": round(imm_qwk, 5),
            "modifiable_lift_roc_auc": round(d_roc, 5),
            "modifiable_lift_roc_ci95": [round(lo_roc, 5), round(hi_roc, 5)],
            "modifiable_lift_pr_auc": round(d_pr, 5),
            "modifiable_lift_pr_ci95": [round(lo_pr, 5), round(hi_pr, 5)],
        }

        if "prob_long_stay_mod_swapped" not in merged.columns:
            raise ValueError(
                "Gate 3 CounterfactualGuard requires 'prob_long_stay_mod_swapped' when --immutable-oof is passed."
            )
        _assert_finite_probs(merged["prob_long_stay_mod_swapped"], "prob_long_stay_mod_swapped")
        p_msw = np.clip(merged["prob_long_stay_mod_swapped"].to_numpy(dtype=float), 0.0, 1.0)
        mod_swap_roc = float(roc_auc_score(y_bin, p_msw))
        g3["mod_swapped_roc_auc"] = round(mod_swap_roc, 5)
        g3["counterfactual_tol"] = round(counterfactual_tol, 5)
        # Full must beat immutable, AND permuting modifiable features must collapse lift back to <= immutable + tol
        gate3_pass = (roc_auc > imm_roc) and (mod_swap_roc <= imm_roc + counterfactual_tol)
        g3["pass"] = bool(gate3_pass)
        out["gate3_counterfactual_guard"] = g3

    out["all_gates_pass"] = bool(swapguard_pass and gate3_pass)
    return out


def evaluate_pawpularity_oof(
    oof_df,
    folds_df=None,
    swapguard_max_pearson: float = 0.04,
    swapguard_min_rmse: float = 20.0,
) -> dict[str, Any]:
    """Fail-closed evaluation gate for Model #2 (PetFinder Pawpularity + 12 photo diagnostics)."""
    import numpy as np
    from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score, root_mean_squared_error

    if folds_df is None:
        folds_df = _load_table(FROZEN_PAWPULARITY_FOLDS)

    req_cols = {"Id", "fold", "pred_pawpularity", "pred_pawpularity_swapped"}
    missing = req_cols - set(oof_df.columns)
    if missing:
        raise ValueError(f"Pawpularity OOF missing required columns: {sorted(missing)}")

    oof = oof_df.copy()
    oof["Id"] = oof["Id"].astype(str)
    folds = folds_df.copy()
    folds["Id"] = folds["Id"].astype(str)

    if len(oof) != len(folds) or set(oof["Id"]) != set(folds["Id"]):
        raise ValueError(f"Id mismatch vs frozen Pawpularity folds: {len(oof)} vs {len(folds)}.")

    merged = folds.merge(oof, on="Id", suffixes=("_frozen", "_oof"), validate="one_to_one")
    if not (merged["fold_frozen"].astype(int) == merged["fold_oof"].astype(int)).all():
        raise ValueError("Pawpularity OOF fold assignments disagree with frozen_pawpularity_folds.csv.")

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
    swap_pearson_r = float(np.corrcoef(y_true, y_swap)[0, 1]) if np.std(y_swap) > 1e-9 else 0.0
    swapguard_pass = (abs(swap_pearson_r) <= swapguard_max_pearson) and (swap_rmse >= swapguard_min_rmse)

    diag_aucs: dict[str, float] = {}
    for col in PAWPULARITY_DIAG_COLS:
        t_col = f"true_{col}"
        p_col = f"pred_{col}"
        if t_col in merged.columns and p_col in merged.columns:
            yt = merged[t_col].to_numpy(dtype=int)
            yp = merged[p_col].to_numpy(dtype=float)
            if len(np.unique(yt)) == 2 and np.all(np.isfinite(yp)):
                diag_aucs[col] = round(float(roc_auc_score(yt, yp)), 5)

    out: dict[str, Any] = {
        "task": "petfinder_pawpularity_vision",
        "split": "frozen_pawpularity_5fold_skf",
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
            "swapguard_min_rmse": round(swapguard_min_rmse, 5),
            "swap_pearson_r": round(swap_pearson_r, 5),
            "swapguard_max_pearson": round(swapguard_max_pearson, 5),
            "pass": bool(swapguard_pass),
        },
        "primary_metric": "rmse",
        "primary_value": round(rmse, 5),
        "swapguard_value": round(abs(swap_pearson_r), 5),
        "swapguard_max": round(swapguard_max_pearson, 5),
        "swapguard_pass": bool(swapguard_pass),
        "all_gates_pass": bool(swapguard_pass),
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Protected evaluation gate with SwapGuard anti-shortcut check.")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", choices=sorted(MODELS.keys()), help="Run built-in synthetic demo model")
    group.add_argument("--petfinder-oof", type=str, help="Evaluate PetFinder Adoption Prediction OOF table (.csv/.parquet)")
    group.add_argument("--pawpularity-oof", type=str, help="Evaluate PetFinder Pawpularity OOF table (.csv/.parquet)")

    ap.add_argument("--immutable-oof", type=str, default=None, help="Immutable-only baseline OOF for Gate 3 CounterfactualGuard")
    ap.add_argument("--n-queries", type=int, default=120)
    ap.add_argument("--n-candidates", type=int, default=12)
    ap.add_argument("--swapguard-max", type=float, default=0.32, help="Max allowed MRR under input-permuted SwapGuard (--demo)")
    ap.add_argument("--swapguard-max-auc", type=float, default=0.53)
    ap.add_argument("--swapguard-max-qwk", type=float, default=0.03)
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args()

    if args.demo:
        panel = make_synthetic_panel(n_queries=args.n_queries, n_candidates=args.n_candidates)
        res = run_eval_with_swapguard(panel, MODELS[args.demo], swapguard_max=args.swapguard_max)
        printable = {k: v for k, v in res.items() if k != "per_query_rr"}
        if args.json:
            print(json.dumps(printable, indent=2))
        else:
            op = "<=" if res["swapguard_pass"] else ">"
            badge = "PASS" if res["swapguard_pass"] else "FAIL (SHORTCUT/LEAK DETECTED)"
            print(f"[eval_gate] model={args.demo} | n={res['n_queries']} | {res['metric']}={res['primary_value']:.5f}")
            print(
                f"[SwapGuard] permuted={res['swapguard_value']:.5f} {op} max={res['swapguard_max']:.5f} "
                f"(chance={res['chance_mrr']:.5f}) -> {badge}"
            )
        return 0 if res["swapguard_pass"] else 3

    if args.petfinder_oof:
        oof_df = _load_table(args.petfinder_oof)
        imm_df = _load_table(args.immutable_oof) if args.immutable_oof else None
        res = evaluate_petfinder_oof(
            oof_df,
            immutable_oof_df=imm_df,
            swapguard_max_auc=args.swapguard_max_auc,
            swapguard_max_qwk=args.swapguard_max_qwk,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            m = res["metrics"]
            g2 = res["gate2_swapguard"]
            print(
                f"[eval_gate:petfinder] ROC-AUC={m['roc_auc']:.5f} | PR-AUC={m['pr_auc']:.5f} | "
                f"QWK={m['qwk']:.5f} | Brier={m['brier']:.5f} | ECE={m['ece']:.5f}"
            )
            print(
                f"[Gate2 SwapGuard] swap_auc={g2['swap_roc_auc']:.5f} (max={g2['swapguard_max_auc']}) | "
                f"swap_qwk={g2['swap_qwk']:.5f} (max={g2['swapguard_max_qwk']}) -> {'PASS' if g2['pass'] else 'FAIL'}"
            )
            if "gate3_counterfactual_guard" in res:
                g3 = res["gate3_counterfactual_guard"]
                print(
                    f"[Gate3 Counterfactual] lift_auc={g3['modifiable_lift_roc_auc']:+.5f} "
                    f"CI95={g3['modifiable_lift_roc_ci95']} | mod_swapped_auc={g3['mod_swapped_roc_auc']:.5f} "
                    f"vs imm={g3['immutable_roc_auc']:.5f} -> {'PASS' if g3['pass'] else 'FAIL'}"
                )
        return 0 if res["all_gates_pass"] else 3

    oof_df = _load_table(args.pawpularity_oof)
    res = evaluate_pawpularity_oof(oof_df)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        m = res["metrics"]
        g2 = res["gate2_swapguard"]
        print(
            f"[eval_gate:pawpularity] RMSE={m['rmse']:.5f} | MAE={m['mae']:.5f} | "
            f"R2={m['r2']:.5f} | r={m['pearson_r']:.5f} | diag_auc={m['diag_mean_roc_auc']}"
        )
        print(
            f"[Gate2 SwapGuard] swap_rmse={g2['swap_rmse']:.5f} (min={g2['swapguard_min_rmse']}) | "
            f"swap_r={g2['swap_pearson_r']:.5f} (max={g2['swapguard_max_pearson']}) -> {'PASS' if g2['pass'] else 'FAIL'}"
        )
    return 0 if res["all_gates_pass"] else 3


if __name__ == "__main__":
    sys.exit(main())

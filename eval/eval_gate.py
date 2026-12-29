#!/usr/bin/env python3
"""Protected evaluation gate with paired bootstrap CI and SwapGuard anti-shortcut check.

DO NOT modify this file inside research branches without explicit human approval.
Adapt `evaluate_custom()` when adopting this template for a real project.

Demo usage:
  python eval/eval_gate.py --demo honest
  python eval/eval_gate.py --demo shortcut
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from demo_pipeline import Candidate, MODELS, Query, make_synthetic_panel  # noqa: E402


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
        raise ValueError("SwapGuard requires at least 2 queries.")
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
    # Theoretical random MRR for uniform rank among M candidates: H_M / M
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Protected evaluation gate with SwapGuard anti-shortcut check.")
    ap.add_argument("--demo", choices=sorted(MODELS.keys()), required=True, help="Run built-in demo model")
    ap.add_argument("--n-queries", type=int, default=120)
    ap.add_argument("--n-candidates", type=int, default=12)
    ap.add_argument("--swapguard-max", type=float, default=0.32, help="Max allowed MRR under input-permuted SwapGuard")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args()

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


if __name__ == "__main__":
    sys.exit(main())

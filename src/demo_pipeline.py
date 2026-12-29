#!/usr/bin/env python3
"""Runnable zero-dependency demo illustrating real signal vs. popularity shortcut.

Used by `eval/eval_gate.py --demo` to verify the full harness (gpuq + SwapGuard + record + board)
on any machine before plugging in a real ML dataset and model.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    cand_id: str
    feature: list[float]
    popularity: float
    is_truth: bool


@dataclass(frozen=True)
class Query:
    qid: str
    input_vec: list[float]
    candidates: list[Candidate]


def make_synthetic_panel(n_queries: int = 120, n_candidates: int = 12, dim: int = 8, seed: int = 42) -> list[Query]:
    """Generate a disjoint synthetic ranking panel with a realistic popularity confound.

    The true candidate has both:
    - genuine match with `query.input_vec`, and
    - moderately higher `popularity` (simulating PubChem / dataset prior shortcuts).
    """
    rng = random.Random(seed)
    queries: list[Query] = []
    for i in range(n_queries):
        qvec = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        qnorm = math.sqrt(sum(x * x for x in qvec)) + 1e-12
        qvec = [x / qnorm for x in qvec]

        cands: list[Candidate] = []
        truth_idx = rng.randrange(n_candidates)
        for j in range(n_candidates):
            if j == truth_idx:
                f = [x + rng.gauss(0.0, 0.55) for x in qvec]
                pop = rng.gauss(1.3, 0.7)
            else:
                f = [rng.gauss(0.0, 1.0) for _ in range(dim)]
                pop = rng.gauss(0.0, 0.9)
            fnorm = math.sqrt(sum(x * x for x in f)) + 1e-12
            f = [x / fnorm for x in f]
            cands.append(Candidate(cand_id=f"q{i}_c{j}", feature=f, popularity=pop, is_truth=(j == truth_idx)))
        queries.append(Query(qid=f"q{i:04d}", input_vec=qvec, candidates=cands))
    return queries


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def score_honest(input_vec: list[float], candidates: list[Candidate]) -> list[float]:
    """Uses genuine input-to-candidate evidence only (passes SwapGuard)."""
    return [_dot(input_vec, c.feature) for c in candidates]


def score_shortcut_popularity(input_vec: list[float], candidates: list[Candidate]) -> list[float]:
    """Cheats using static popularity prior and ignores query input (caught by SwapGuard)."""
    _ = input_vec
    return [c.popularity for c in candidates]


def score_hybrid_leaky(input_vec: list[float], candidates: list[Candidate]) -> list[float]:
    """Blends real evidence with heavy popularity shortcut (tests SwapGuard threshold tuning)."""
    return [0.35 * _dot(input_vec, c.feature) + 0.65 * c.popularity for c in candidates]


MODELS = {
    "honest": score_honest,
    "shortcut": score_shortcut_popularity,
    "hybrid": score_hybrid_leaky,
}

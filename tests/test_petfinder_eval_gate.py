#!/usr/bin/env python3
"""Unit tests for frozen RescuerID folds and fail-closed PetFinder / Pawpularity eval gates."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))

import eval_gate  # noqa: E402


class TestFrozenFolds(unittest.TestCase):
    def test_frozen_rescuer_folds_zero_leakage(self) -> None:
        df = pd.read_csv(eval_gate.FROZEN_RESCUER_FOLDS)
        audit = eval_gate.verify_rescuer_folds(df)
        self.assertEqual(audit["n_pets"], 14993)
        self.assertEqual(audit["n_rescuers"], 5595)
        self.assertEqual(audit["n_folds"], 5)
        self.assertEqual(audit["leaked_rescuers"], 0)

    def test_leaked_rescuer_raises(self) -> None:
        df = pd.DataFrame(
            {
                "PetID": ["a", "b", "c", "d"],
                "RescuerID": ["r1", "r1", "r2", "r3"],
                "AdoptionSpeed": [1, 4, 2, 4],
                "is_long_stay": [0, 1, 0, 1],
                "fold": [0, 1, 0, 1],
            }
        )
        with self.assertRaises(ValueError):
            eval_gate.verify_rescuer_folds(df)

    def test_frozen_pawpularity_folds_valid(self) -> None:
        df = pd.read_csv(eval_gate.FROZEN_PAWPULARITY_FOLDS)
        self.assertEqual(len(df), 9912)
        self.assertEqual(df["fold"].nunique(), 5)
        self.assertFalse(df["Id"].duplicated().any())


class TestPetFinderEvalGate(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(2026)
        n = 2500
        rescuers = [f"r_{i // 5}" for i in range(n)]
        folds = np.array([(i // 5) % 5 for i in range(n)])
        speed = rng.integers(0, 5, size=n)
        self.folds_df = pd.DataFrame(
            {
                "PetID": [f"p_{i}" for i in range(n)],
                "RescuerID": rescuers,
                "AdoptionSpeed": speed,
                "is_long_stay": (speed == 4).astype(int),
                "fold": folds,
            }
        )
        self.perm = eval_gate.get_within_fold_derangement(folds, seed=2026)

    def test_honest_full_and_counterfactual_pass(self) -> None:
        rng = np.random.default_rng(7)
        y = self.folds_df["is_long_stay"].to_numpy()
        spd = self.folds_df["AdoptionSpeed"].to_numpy()
        imm_signal = np.clip(0.2 + 0.35 * y + rng.normal(0, 0.18, len(y)), 0.01, 0.99)
        mod_signal = np.clip(0.15 * y + rng.normal(0, 0.10, len(y)), -0.3, 0.3)
        full_p = np.clip(imm_signal + mod_signal, 0.01, 0.99)
        mod_swapped_p = np.clip(imm_signal + mod_signal[self.perm], 0.01, 0.99)

        imm_oof = pd.DataFrame(
            {
                "PetID": self.folds_df["PetID"],
                "fold": self.folds_df["fold"],
                "prob_long_stay": imm_signal,
                "pred_speed_class": spd,
                "prob_long_stay_swapped": imm_signal[self.perm],
                "pred_speed_class_swapped": spd[self.perm],
            }
        )
        full_oof = pd.DataFrame(
            {
                "PetID": self.folds_df["PetID"],
                "fold": self.folds_df["fold"],
                "prob_long_stay": full_p,
                "pred_speed_class": spd,
                "prob_long_stay_swapped": full_p[self.perm],
                "pred_speed_class_swapped": spd[self.perm],
                "prob_long_stay_mod_swapped": mod_swapped_p,
            }
        )
        res = eval_gate.evaluate_petfinder_oof(
            full_oof, folds_df=self.folds_df, immutable_oof_df=imm_oof, n_boot=50
        )
        self.assertTrue(res["all_gates_pass"], msg=res)
        self.assertTrue(res["gate2_swapguard"]["pass"])
        self.assertTrue(res["gate3_counterfactual_guard"]["pass"])
        self.assertGreater(res["gate3_counterfactual_guard"]["modifiable_lift_roc_auc"], 0.0)

    def test_shortcut_fails_swapguard(self) -> None:
        rng = np.random.default_rng(11)
        y = self.folds_df["is_long_stay"].to_numpy()
        spd = self.folds_df["AdoptionSpeed"].to_numpy()
        leaked_p = np.clip(0.2 + 0.6 * y + rng.normal(0, 0.1, len(y)), 0.01, 0.99)
        bad_oof = pd.DataFrame(
            {
                "PetID": self.folds_df["PetID"],
                "fold": self.folds_df["fold"],
                "prob_long_stay": leaked_p,
                "pred_speed_class": spd,
                # Shortcut model ignores input permutation and still outputs true label
                "prob_long_stay_swapped": leaked_p,
                "pred_speed_class_swapped": spd,
            }
        )
        res = eval_gate.evaluate_petfinder_oof(bad_oof, folds_df=self.folds_df, n_boot=20)
        self.assertFalse(res["gate2_swapguard"]["pass"])
        self.assertFalse(res["all_gates_pass"])

    def test_pawpularity_honest_and_shortcut(self) -> None:
        rng = np.random.default_rng(99)
        n = 2500
        folds_df = pd.DataFrame(
            {
                "Id": [f"img_{i}" for i in range(n)],
                "Pawpularity": np.clip(rng.normal(38.0, 20.5, n), 1, 100).round().astype(int),
                "fold": np.arange(n) % 5,
            }
        )
        perm = eval_gate.get_within_fold_derangement(folds_df["fold"].to_numpy(), seed=2026)
        pred = np.clip(0.55 * folds_df["Pawpularity"].to_numpy() + 17.0 + rng.normal(0, 8.0, n), 1, 100)
        honest = pd.DataFrame(
            {
                "Id": folds_df["Id"],
                "fold": folds_df["fold"],
                "pred_pawpularity": pred,
                "pred_pawpularity_swapped": pred[perm],
            }
        )
        res_ok = eval_gate.evaluate_pawpularity_oof(honest, folds_df=folds_df, swapguard_min_rmse=18.0)
        self.assertTrue(res_ok["all_gates_pass"], msg=res_ok)

        shortcut = honest.copy()
        shortcut["pred_pawpularity_swapped"] = pred
        res_bad = eval_gate.evaluate_pawpularity_oof(shortcut, folds_df=folds_df, swapguard_min_rmse=18.0)
        self.assertFalse(res_bad["all_gates_pass"])


if __name__ == "__main__":
    unittest.main()

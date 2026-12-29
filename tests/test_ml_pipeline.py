#!/usr/bin/env python3
"""End-to-end verification tests for FurFund Studio ML bundle, ONNX contract,
exact TreeSHAP, monotone counterfactual PhotoAmt 0..8 sweep, complete catalog hydration,
canonical business formulas, SwapGuard arm parity, and CPU latency budget."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(ROOT / "eval"))

import eval_gate  # noqa: E402
from ml.config import (  # noqa: E402
    BUSINESS_FORMULAS,
    DEFAULT_RELEASE_DIR,
    DIAG_FEATURE_NAMES,
    FROZEN_PAWPULARITY_FOLDS,
    FROZEN_RESCUER_FOLDS,
    IMMUTABLE_FEATURES,
    MODIFIABLE_FEATURES,
    OPENCV_FEATURE_NAMES,
    SPEED_CLASS_EXPECTED_DAYS,
    WORK_DIR,
    estimate_monthly_care_rm,
)
from ml.inference import FurFundInferenceEngine  # noqa: E402

RELEASE_DIR = Path(os.environ.get("FURFUND_ARTIFACTS_DIR", str(DEFAULT_RELEASE_DIR)))

REQUIRED_FILES_AND_MAX_MB = {
    "manifest.json": 0.05,
    "pawpularity_vision.onnx": 10.0,
    "lgbm_long_stay.txt": 4.0,
    "lgbm_long_stay_calibrator.json": 0.02,
    "lgbm_adoption_speed.txt": 4.0,
    "text_pipeline.json": 3.0,
    "shelter_catalog.parquet": 8.0,
    "twin_index.npz": 6.0,
}

REQUIRED_CATALOG_COLS = (
    [
        "PetID",
        "RescuerID",
        "Name",
        "Type",
        "TypeName",
        "Age",
        "Breed1",
        "Breed2",
        "BreedName",
        "Gender",
        "Color1",
        "Color2",
        "Color3",
        "ColorName",
        "MaturitySize",
        "FurLength",
        "Vaccinated",
        "Dewormed",
        "Sterilized",
        "Health",
        "Quantity",
        "Fee",
        "State",
        "StateName",
        "VideoAmt",
        "PhotoAmt",
        "Description",
        "primary_image_relpath",
        "prob_long_stay",
        "pred_speed_class",
        "expected_stay_days",
        "est_monthly_care_rm",
        "funding_priority_score",
        "pawpularity_score",
    ]
    + DIAG_FEATURE_NAMES
    + OPENCV_FEATURE_NAMES
    + ["top_risk_factors_json", "modifiable_uplift_potential"]
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class TestFurFundMLBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not (RELEASE_DIR / "manifest.json").exists():
            raise unittest.SkipTest(f"Release bundle not found at {RELEASE_DIR}")
        cls.manifest = json.loads((RELEASE_DIR / "manifest.json").read_text(encoding="utf-8"))
        cls.engine = FurFundInferenceEngine(RELEASE_DIR)

    def test_bundle_files_sizes_and_sha256(self) -> None:
        total_bytes = 0
        for fname, max_mb in REQUIRED_FILES_AND_MAX_MB.items():
            p = RELEASE_DIR / fname
            self.assertTrue(p.exists(), f"Missing release artifact: {p}")
            sz = p.stat().st_size
            total_bytes += sz
            mb = sz / (1024 * 1024)
            self.assertLess(mb, max_mb, f"{fname} size {mb:.3f} MB exceeds {max_mb} MB limit")
            if fname != "manifest.json":
                expected_sha = self.manifest["files"][fname]["sha256"]
                self.assertEqual(_sha256(p), expected_sha, f"SHA256 mismatch for {fname}")

        total_mb = total_bytes / (1024 * 1024)
        self.assertLess(total_mb, 20.0, f"Total bundle {total_mb:.3f} MB exceeds 20 MB budget")

    def test_manifest_provenance_gates_and_business_formulas(self) -> None:
        # Exact frozen fold SHA256 provenance
        self.assertEqual(self.manifest["frozen_folds_sha256"], _sha256(FROZEN_RESCUER_FOLDS))
        self.assertEqual(self.manifest["pawpularity_folds_sha256"], _sha256(FROZEN_PAWPULARITY_FOLDS))

        gates = self.manifest["gates"]
        self.assertTrue(gates["rescuer_zero_leakage"])
        self.assertTrue(gates["swapguard_pass"])
        self.assertTrue(gates["counterfactual_guard_pass"])
        self.assertTrue(gates["pawpularity_swapguard_pass"])
        self.assertTrue(gates["all_gates_pass"])

        self.assertEqual(self.manifest["immutable_features"], IMMUTABLE_FEATURES)
        self.assertEqual(self.manifest["modifiable_features"], MODIFIABLE_FEATURES)
        self.assertEqual(len(self.manifest["qwk_thresholds"]), 4)

        cv = self.manifest["cv_metrics"]
        for key in [
            "roc_auc",
            "pr_auc",
            "qwk",
            "brier",
            "ece",
            "immutable_roc_auc",
            "immutable_pr_auc",
            "immutable_qwk",
            "modifiable_lift_roc_auc",
            "modifiable_lift_roc_ci95",
            "modifiable_lift_pr_auc",
            "modifiable_lift_pr_ci95",
            "live_surrogate_roc_auc",
            "live_surrogate_qwk",
            "pawpularity_rmse",
            "pawpularity_pearson_r",
            "diag_mean_auc",
            "pawpularity_onnx_rmse",
            "pawpularity_pytorch_rmse",
            "pawpularity_pytorch_diag_mean_auc",
            "vision_eval_label",
        ]:
            self.assertIn(key, cv, f"Missing cv_metrics key: {key}")

        self.assertEqual(cv["pawpularity_rmse"], cv["pawpularity_onnx_rmse"])
        self.assertGreater(cv["modifiable_lift_roc_auc"], 0.0)
        self.assertGreater(cv["modifiable_lift_roc_ci95"][0], 0.0)
        self.assertGreater(cv["live_surrogate_roc_auc"], cv["immutable_roc_auc"])

        # Canonical shared business formulas
        bf = self.manifest["business_formulas"]
        self.assertEqual(bf, BUSINESS_FORMULAS)
        self.assertEqual(bf["version"], "1.0")
        self.assertEqual(bf["speed_class_expected_days"], {"0": 1, "1": 5, "2": 18, "3": 60, "4": 150})

    def test_vision_oof_swapguard_arm_parity(self) -> None:
        for fname in ("oof_pawpularity_pytorch.parquet", "oof_pawpularity_onnx.parquet"):
            p = WORK_DIR / fname
            if not p.exists():
                continue
            df = pd.read_parquet(p)
            perm = eval_gate.get_within_fold_derangement(df["fold"].to_numpy(dtype=int), seed=2026)
            pred = df["pred_pawpularity"].to_numpy(dtype=float)
            swapped = df["pred_pawpularity_swapped"].to_numpy(dtype=float)
            max_diff = float(np.max(np.abs(swapped - pred[perm])))
            self.assertLess(max_diff, 1e-5, f"{fname} SwapGuard arm parity diff={max_diff}")

    def test_onnx_contract_shapes_and_normalization(self) -> None:
        sess = ort.InferenceSession(
            str(RELEASE_DIR / "pawpularity_vision.onnx"),
            providers=["CPUExecutionProvider"],
        )
        in_names = [i.name for i in sess.get_inputs()]
        out_names = [o.name for o in sess.get_outputs()]
        self.assertEqual(in_names, ["pixel_values"])
        self.assertEqual(out_names, ["pawpularity", "diagnostics_logits", "embedding"])

        for batch_size in (1, 2):
            x = np.random.randn(batch_size, 3, 224, 224).astype(np.float32)
            paw, diag, emb = sess.run(None, {"pixel_values": x})
            self.assertEqual(paw.shape, (batch_size, 1))
            self.assertEqual(diag.shape, (batch_size, 12))
            self.assertEqual(emb.ndim, 2)
            self.assertEqual(emb.shape[0], batch_size)
            self.assertLessEqual(emb.shape[1], 128)
            self.assertTrue(np.all(np.isfinite(paw)))
            self.assertTrue(np.all(np.isfinite(diag)))
            self.assertTrue(np.all(np.isfinite(emb)))
            self.assertTrue(np.all((paw >= 0.0) & (paw <= 100.0)))
            norms = np.linalg.norm(emb, axis=1)
            np.testing.assert_allclose(norms, np.ones(batch_size), atol=1e-3)

    def test_shelter_catalog_complete_inputs_and_formulas(self) -> None:
        cat = pd.read_parquet(RELEASE_DIR / "shelter_catalog.parquet")
        self.assertEqual(len(cat), 14993)
        for col in REQUIRED_CATALOG_COLS:
            self.assertIn(col, cat.columns, f"Missing catalog column: {col}")
        self.assertTrue(np.all(np.isfinite(cat["prob_long_stay"].to_numpy())))
        self.assertTrue(set(cat["pred_speed_class"].unique().tolist()).issubset({0, 1, 2, 3, 4}))
        self.assertTrue((cat["modifiable_uplift_potential"] >= 0.0).all())

        # Verify canonical care-cost and stay-days formulas match catalog rows identically
        for row in cat.iloc[:50].itertuples(index=False):
            expected_rm = estimate_monthly_care_rm(
                row.Type, row.MaturitySize, row.Health, row.Quantity,
                row.Vaccinated, row.Dewormed, row.Sterilized,
            )
            self.assertAlmostEqual(float(row.est_monthly_care_rm), expected_rm, places=2)
            self.assertAlmostEqual(
                float(row.expected_stay_days),
                float(SPEED_CLASS_EXPECTED_DAYS[int(row.pred_speed_class)]),
                places=2,
            )

        # Validate TreeSHAP JSON entries on sample rows
        for raw_json in cat["top_risk_factors_json"].iloc[:20]:
            factors = json.loads(raw_json)
            self.assertEqual(len(factors), 5)
            for item in factors:
                self.assertIn(item["group"], {"immutable", "modifiable"})
                self.assertIn("feature", item)
                self.assertIn("label", item)
                self.assertIn("shap_value", item)

    def test_treeshap_and_monotone_photoamt_sweep_0_to_8(self) -> None:
        poor_pet = {
            "Type": 1,
            "Name": "",
            "Age": 18,
            "Breed1": 307,
            "Breed2": 0,
            "Gender": 1,
            "Color1": 1,
            "Color2": 2,
            "Color3": 0,
            "MaturitySize": 2,
            "FurLength": 1,
            "Vaccinated": 3,
            "Dewormed": 3,
            "Sterilized": 3,
            "Health": 1,
            "Quantity": 1,
            "Fee": 0,
            "State": 41326,
            "VideoAmt": 0,
            "PhotoAmt": 0,
            "Description": "dog",
        }
        res_poor = self.engine.score_pet(poor_pet, simulate_counterfactual=True)
        self.assertGreaterEqual(res_poor["prob_long_stay"], 0.0)
        self.assertLessEqual(res_poor["prob_long_stay"], 1.0)
        self.assertGreater(len(res_poor["top_risk_factors"]), 0)
        self.assertGreater(res_poor["counterfactual_uplift"]["risk_reduction"], 0.0)

        # Strict PhotoAmt = 0..8 sweep holding all other levers fixed
        # (for PhotoAmt >= 1, hold identical fixed vision values so only PhotoAmt varies)
        base_pet = {
            **poor_pet,
            "Name": "Kopi",
            "medical_info_unknown_count": 0,
            "Description": (
                "Meet Kopi, a friendly and playful rescued dog in Selangor! "
                "Vet checked, healthy, vaccinated, dewormed, and house-trained. "
                "Please WhatsApp 012-3456789 to adopt."
            ),
            "pawpularity_score": 45.0,
            "photo_blur_prob": 0.10,
            "photo_occlusion_prob": 0.10,
            "photo_eyes_prob": 0.80,
            "photo_face_prob": 0.85,
            "photo_cv_sharpness": 5.5,
        }
        probs = [
            self.engine.score_pet({**base_pet, "PhotoAmt": k}, simulate_counterfactual=False)["prob_long_stay"]
            for k in range(0, 9)
        ]
        for k in range(0, 8):
            self.assertLessEqual(
                probs[k + 1],
                probs[k] + 1e-6,
                f"PhotoAmt sweep non-monotone at {k}->{k+1}: probs={probs}",
            )
        self.assertLess(probs[8], probs[0], f"Expected PhotoAmt 0->8 risk drop: probs={probs}")

        # Additional single-lever monotone checks
        p_unk3 = self.engine.score_pet({**base_pet, "PhotoAmt": 4, "medical_info_unknown_count": 3}, simulate_counterfactual=False)["prob_long_stay"]
        p_unk0 = self.engine.score_pet({**base_pet, "PhotoAmt": 4, "medical_info_unknown_count": 0}, simulate_counterfactual=False)["prob_long_stay"]
        self.assertLessEqual(p_unk0, p_unk3 + 1e-6)

        p_paw20 = self.engine.score_pet({**base_pet, "PhotoAmt": 4, "pawpularity_score": 20.0}, simulate_counterfactual=False)["prob_long_stay"]
        p_paw75 = self.engine.score_pet({**base_pet, "PhotoAmt": 4, "pawpularity_score": 75.0}, simulate_counterfactual=False)["prob_long_stay"]
        self.assertLessEqual(p_paw75, p_paw20 + 1e-6)

    def test_photo_scoring_twins_exclude_self_and_cpu_latency(self) -> None:
        img = np.random.randint(0, 255, size=(280, 320, 3), dtype=np.uint8)
        res = self.engine.score_photo(img, top_k_twins=3)
        self.assertGreaterEqual(res["pawpularity_score"], 0.0)
        self.assertLessEqual(res["pawpularity_score"], 100.0)
        self.assertEqual(len(res["diagnostics"]), 12)
        self.assertEqual(len(res["shelter_twins"]), 3)
        twin_ids = [t["pet_id"] for t in res["shelter_twins"]]
        self.assertEqual(len(set(twin_ids)), 3)

        # Verify exclude_pet_id prevents self-matching
        first_id = twin_ids[0]
        res_excl = self.engine.score_photo(img, top_k_twins=3, exclude_pet_id=first_id)
        excl_ids = [t["pet_id"] for t in res_excl["shelter_twins"]]
        self.assertNotIn(first_id, excl_ids)
        self.assertEqual(len(set(excl_ids)), 3)

        bench = self.engine.benchmark_cpu(n_iters=25)
        self.assertLess(
            bench["p50_ms"],
            50.0,
            f"Combined CPU latency p50={bench['p50_ms']} ms exceeds 50 ms budget: {bench}",
        )


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""End-to-end verification tests for FurFund Studio ML bundle, ONNX contract,
exact TreeSHAP, monotone counterfactual directionality, and CPU latency budget."""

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

from ml.config import DEFAULT_RELEASE_DIR, IMMUTABLE_FEATURES, MODIFIABLE_FEATURES  # noqa: E402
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

REQUIRED_CATALOG_COLS = [
    "PetID",
    "RescuerID",
    "Name",
    "Type",
    "TypeName",
    "Age",
    "Breed1",
    "BreedName",
    "Gender",
    "Color1",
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
    "PhotoAmt",
    "Description",
    "primary_image_relpath",
    "prob_long_stay",
    "pred_speed_class",
    "expected_stay_days",
    "est_monthly_care_rm",
    "funding_priority_score",
    "pawpularity_score",
    "photo_blur_prob",
    "photo_occlusion_prob",
    "photo_eyes_prob",
    "photo_face_prob",
    "photo_near_prob",
    "photo_cv_sharpness",
    "photo_cv_brightness",
    "top_risk_factors_json",
    "modifiable_uplift_potential",
]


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

    def test_manifest_gates_and_schema(self) -> None:
        gates = self.manifest["gates"]
        self.assertTrue(gates["rescuer_zero_leakage"])
        self.assertTrue(gates["swapguard_pass"])
        self.assertTrue(gates["counterfactual_guard_pass"])
        self.assertTrue(gates["pawpularity_swapguard_pass"])
        self.assertTrue(gates["all_gates_pass"])

        self.assertEqual(self.manifest["immutable_features"], IMMUTABLE_FEATURES)
        self.assertEqual(self.manifest["modifiable_features"], MODIFIABLE_FEATURES)
        self.assertEqual(len(self.manifest["qwk_thresholds"]), 4)
        self.assertGreater(self.manifest["cv_metrics"]["modifiable_lift_roc_auc"], 0.0)
        self.assertGreater(self.manifest["cv_metrics"]["modifiable_lift_roc_ci95"][0], 0.0)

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

    def test_shelter_catalog_schema_and_oof_validity(self) -> None:
        cat = pd.read_parquet(RELEASE_DIR / "shelter_catalog.parquet")
        self.assertEqual(len(cat), 14993)
        for col in REQUIRED_CATALOG_COLS:
            self.assertIn(col, cat.columns, f"Missing catalog column: {col}")
        self.assertTrue(np.all(np.isfinite(cat["prob_long_stay"].to_numpy())))
        self.assertTrue(set(cat["pred_speed_class"].unique().tolist()).issubset({0, 1, 2, 3, 4}))
        self.assertTrue((cat["modifiable_uplift_potential"] >= 0.0).all())

        # Validate TreeSHAP JSON entries on sample rows
        for raw_json in cat["top_risk_factors_json"].iloc[:20]:
            factors = json.loads(raw_json)
            self.assertEqual(len(factors), 5)
            for item in factors:
                self.assertIn(item["group"], {"immutable", "modifiable"})
                self.assertIn("feature", item)
                self.assertIn("label", item)
                self.assertIn("shap_value", item)

    def test_treeshap_and_monotone_counterfactual_directionality(self) -> None:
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
        for item in res_poor["top_risk_factors"]:
            self.assertIn(item["group"], {"immutable", "modifiable"})

        # Apply strictly modifiable improvements while keeping ALL immutable traits identical
        improved_pet = dict(poor_pet)
        improved_pet.update(
            {
                "Name": "Kopi",
                "PhotoAmt": 7,
                "medical_info_unknown_count": 0,
                "Description": (
                    "Meet Kopi, a friendly and playful rescued dog in Selangor! "
                    "Vet checked, healthy, vaccinated, dewormed, and house-trained. "
                    "Manja and gentle with people. Please WhatsApp 012-3456789 to adopt "
                    "and give Kopi a forever home."
                ),
                "pawpularity_score": 72.0,
                "photo_blur_prob": 0.03,
                "photo_occlusion_prob": 0.04,
                "photo_eyes_prob": 0.90,
                "photo_face_prob": 0.94,
                "photo_cv_sharpness": 6.0,
            }
        )
        res_imp = self.engine.score_pet(improved_pet, simulate_counterfactual=False)
        self.assertLess(
            res_imp["prob_long_stay"],
            res_poor["prob_long_stay"],
            f"Expected improved listing risk {res_imp['prob_long_stay']} < poor risk {res_poor['prob_long_stay']}",
        )
        self.assertGreater(res_poor["counterfactual_uplift"]["risk_reduction"], 0.0)

        # Single-lever monotone checks (PhotoAmt, medical_info_unknown_count, pawpularity_score)
        p_photo1 = self.engine.score_pet({**improved_pet, "PhotoAmt": 1}, simulate_counterfactual=False)["prob_long_stay"]
        p_photo7 = self.engine.score_pet({**improved_pet, "PhotoAmt": 7}, simulate_counterfactual=False)["prob_long_stay"]
        self.assertLessEqual(p_photo7, p_photo1 + 1e-6)

        p_unk3 = self.engine.score_pet({**improved_pet, "medical_info_unknown_count": 3}, simulate_counterfactual=False)["prob_long_stay"]
        p_unk0 = self.engine.score_pet({**improved_pet, "medical_info_unknown_count": 0}, simulate_counterfactual=False)["prob_long_stay"]
        self.assertLessEqual(p_unk0, p_unk3 + 1e-6)

        p_paw20 = self.engine.score_pet({**improved_pet, "pawpularity_score": 20.0}, simulate_counterfactual=False)["prob_long_stay"]
        p_paw75 = self.engine.score_pet({**improved_pet, "pawpularity_score": 75.0}, simulate_counterfactual=False)["prob_long_stay"]
        self.assertLessEqual(p_paw75, p_paw20 + 1e-6)

    def test_photo_scoring_twins_and_cpu_latency_budget(self) -> None:
        img = np.random.randint(0, 255, size=(280, 320, 3), dtype=np.uint8)
        res = self.engine.score_photo(img, top_k_twins=3)
        self.assertGreaterEqual(res["pawpularity_score"], 0.0)
        self.assertLessEqual(res["pawpularity_score"], 100.0)
        self.assertEqual(len(res["diagnostics"]), 12)
        self.assertEqual(len(res["shelter_twins"]), 3)
        twin_ids = [t["pet_id"] for t in res["shelter_twins"]]
        self.assertEqual(len(set(twin_ids)), 3)

        bench = self.engine.benchmark_cpu(n_iters=25)
        self.assertLess(
            bench["p50_ms"],
            50.0,
            f"Combined CPU latency p50={bench['p50_ms']} ms exceeds 50 ms budget: {bench}",
        )


if __name__ == "__main__":
    unittest.main()

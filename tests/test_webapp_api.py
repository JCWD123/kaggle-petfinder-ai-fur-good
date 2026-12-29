"""API contract, security, SQLite WAL persistence, and live_ml loader tests for FurFund Studio."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from PIL import Image

from webapp.backend.config import DEFAULT_FRONTEND_DIST, MAX_UPLOAD_BYTES, PAWPULARITY_DIAGNOSTICS
from webapp.backend.main import create_app


def _make_sample_jpeg(width: int = 240, height: int = 180, color: tuple[int, int, int] = (95, 72, 54)) -> bytes:
    arr = np.full((height, width, 3), color, dtype=np.uint8)
    # Add a contrasting brighter central region to simulate pet face/eyes
    arr[45:135, 65:175] = [185, 145, 110]
    arr[75:90, 95:110] = [25, 25, 25]
    arr[75:90, 130:145] = [25, 25, 25]
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


class TestFurFundWebAppAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.tmp_path = Path(cls._tmpdir.name)
        cls.db_path = cls.tmp_path / "furfund_test.db"
        cls.empty_artifacts = cls.tmp_path / "no_artifacts"
        cls.app = create_app(
            artifacts_dir=cls.empty_artifacts,
            db_path=cls.db_path,
            frontend_dist=DEFAULT_FRONTEND_DIST,
        )
        cls.client = TestClient(cls.app)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_01_health_endpoint(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["mode"], "demo_fallback")
        self.assertFalse(data["model_loaded"])
        self.assertTrue(data["sqlite_wal"])
        self.assertGreater(data["catalog_count"], 0)
        self.assertGreaterEqual(data["uptime_s"], 0.0)

    def test_02_catalog_rescuers_pets_and_detail(self) -> None:
        r_resc = self.client.get("/api/catalog/rescuers?limit=5")
        self.assertEqual(r_resc.status_code, 200)
        rescuers = r_resc.json()
        self.assertGreater(len(rescuers), 0)
        self.assertIn("total_monthly_rm_at_risk", rescuers[0])

        r_pets = self.client.get("/api/catalog/pets?pet_type=1&min_risk=0.3&limit=6&care_multiplier=1.25")
        self.assertEqual(r_pets.status_code, 200)
        payload = r_pets.json()
        self.assertEqual(payload["mode"], "demo_fallback")
        self.assertGreater(payload["total"], 0)
        self.assertGreater(len(payload["items"]), 0)
        self.assertGreater(len(payload["featured_examples"]), 0)

        pid = payload["items"][0]["pet_id"]
        r_det = self.client.get(f"/api/catalog/pets/{pid}")
        self.assertEqual(r_det.status_code, 200)
        det = r_det.json()
        self.assertEqual(det["pet"]["pet_id"], pid)
        self.assertEqual(len(det["milestones"]), 4)
        self.assertGreater(len(det["shap_contributions"]), 0)
        self.assertIn("simpsons_paradox_note", det["counterfactual"])

        r_404 = self.client.get("/api/catalog/pets/nonexistent999")
        self.assertEqual(r_404.status_code, 404)

    def test_03_images_and_path_traversal_defense(self) -> None:
        # Path traversal & invalid PetID attacks MUST be blocked
        for bad_id in ["../README.md", "..%2F..%2Fetc%2Fpasswd", "abc/def", "bad$id!", ".env"]:
            r = self.client.get(f"/api/images/{bad_id}")
            self.assertIn(r.status_code, (400, 404), msg=f"Path traversal not blocked for {bad_id}: {r.status_code}")

        # 0-photo pet returns warm editorial placeholder SVG
        r_zero = self.client.get("/api/catalog/pets?sort_by=photos_asc&limit=5")
        zero_pets = [p for p in r_zero.json()["items"] if p["photo_amt"] == 0]
        if zero_pets:
            r_svg = self.client.get(f"/api/images/{zero_pets[0]['pet_id']}")
            self.assertEqual(r_svg.status_code, 200)
            self.assertIn("image/svg+xml", r_svg.headers["content-type"])
            self.assertIn(b"NEEDS FIRST PHOTO", r_svg.content)

        # Valid pet with photo serves JPEG (or SVG if dataset images unavailable)
        r_feat = self.client.get("/api/catalog/pets?limit=3").json()["featured_examples"]
        r_img = self.client.get(f"/api/images/{r_feat[0]['pet_id']}")
        self.assertEqual(r_img.status_code, 200)
        self.assertTrue(
            r_img.headers["content-type"].startswith("image/jpeg")
            or r_img.headers["content-type"].startswith("image/svg+xml")
        )

    def test_04_score_pet_treeshap_and_counterfactual_guard(self) -> None:
        req = {
            "name": "Kopi",
            "type": 1,
            "age": 30,
            "breed1": 307,
            "health": 2,
            "quantity": 1,
            "vaccinated": 3,
            "dewormed": 3,
            "sterilized": 3,
            "photo_amt": 0,
            "fee": 0,
            "description": "Needs help.",
            "sim_photo_amt": 6,
            "sim_pawpularity_score": 72,
            "sim_resolve_unknown_medical": True,
            "sim_add_story_and_cta": True,
        }
        r = self.client.post("/api/score/pet", json=req)
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertGreaterEqual(d["latency_ms"], 0.0)
        self.assertGreater(d["prob_long_stay"], 0.45)
        self.assertLess(d["counterfactual"]["simulated_prob"], d["counterfactual"]["baseline_prob"])
        self.assertGreater(d["counterfactual"]["risk_delta"], 0.1)
        for immutable in ("Age", "Sterilized", "Breed1", "Health"):
            self.assertIn(immutable, d["counterfactual"]["immutable_locked"])
        self.assertGreater(len(d["shap_contributions"]), 5)

    def test_05_score_photo_auto_enhance_twins_and_size_limit(self) -> None:
        jpg = _make_sample_jpeg()
        r = self.client.post(
            "/api/score/photo",
            files={"file": ("pet.jpg", jpg, "image/jpeg")},
            data={"auto_enhance": "true"},
        )
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertGreaterEqual(d["pawpularity_score"], 1.0)
        self.assertLessEqual(d["pawpularity_score"], 100.0)
        self.assertEqual(len(d["diagnostics"]), 12)
        self.assertEqual({x["name"] for x in d["diagnostics"]}, set(PAWPULARITY_DIAGNOSTICS))
        self.assertTrue(d["auto_enhanced"])
        self.assertIsNotNone(d["enhanced_pawpularity_score"])
        self.assertIsNotNone(d["enhanced_image_base64"])
        self.assertTrue(d["enhanced_image_base64"].startswith("data:image/jpeg;base64,"))
        self.assertGreater(len(d["shelter_twins"]), 0)
        self.assertLessEqual(len(d["shelter_twins"]), 3)

        # Reject > 8 MB uploads with HTTP 413
        oversized = b"\xff\xd8\xff" + b"0" * (MAX_UPLOAD_BYTES + 2048)
        r_big = self.client.post(
            "/api/score/photo",
            files={"file": ("huge.jpg", oversized, "image/jpeg")},
        )
        self.assertEqual(r_big.status_code, 413)

        # Reject invalid non-image bytes with HTTP 400
        r_bad = self.client.post(
            "/api/score/photo",
            files={"file": ("not_image.jpg", b"hello world not an image", "image/jpeg")},
        )
        self.assertEqual(r_bad.status_code, 400)

    def test_06_sqlite_wal_pledge_persistence_and_campaigns(self) -> None:
        pets = self.client.get("/api/catalog/pets?limit=2").json()["items"]
        pet = pets[0]

        r_pledge = self.client.post(
            "/api/campaigns/pledge",
            json={
                "pet_id": pet["pet_id"],
                "pet_name": pet["name"],
                "rescuer_id": pet["rescuer_id"],
                "milestone_id": "vaccination",
                "milestone_label": "Core Vaccination",
                "amount_rm": 80.0,
                "donor_name": "Unit Test Donor",
                "pledge_type": "milestone",
                "note": "Stay healthy!",
            },
        )
        self.assertEqual(r_pledge.status_code, 200)
        rec = r_pledge.json()["receipt"]
        self.assertTrue(rec["receipt_id"].startswith("FF-"))
        self.assertEqual(rec["verified_storage"], "sqlite_wal")
        self.assertEqual(rec["amount_rm"], 80.0)
        self.assertGreaterEqual(rec["pet_total_funded_rm"], 80.0)

        # Campaign bundle pledge
        r_bundle = self.client.post(
            "/api/campaigns/pledge",
            json={
                "pet_id": pet["pet_id"],
                "pet_name": "Bundle Test",
                "milestone_id": "campaign_bundle",
                "milestone_label": "Micro-Campaign Bundle",
                "amount_rm": 150.0,
                "donor_name": "Shelter Lead",
                "pledge_type": "campaign_bundle",
                "bundled_pet_ids": [p["pet_id"] for p in pets],
            },
        )
        self.assertEqual(r_bundle.status_code, 200)

        # Verify persistence via GET /api/campaigns and a brand-new app instance on the same SQLite DB
        r_camp = self.client.get("/api/campaigns")
        self.assertEqual(r_camp.status_code, 200)
        camp = r_camp.json()
        self.assertTrue(camp["sqlite_wal"])
        self.assertGreaterEqual(camp["total_pledged_rm"], 230.0)
        self.assertGreaterEqual(camp["total_pledges"], 2)
        self.assertGreaterEqual(len(camp["campaigns"]), 1)

        app2 = create_app(artifacts_dir=self.empty_artifacts, db_path=self.db_path)
        camp2 = TestClient(app2).get("/api/campaigns").json()
        self.assertEqual(camp2["total_pledged_rm"], camp["total_pledged_rm"])

    def test_07_economics_and_copy_polish(self) -> None:
        r = self.client.get("/api/metrics/economics")
        self.assertEqual(r.status_code, 200)
        econ = r.json()
        self.assertIn("pet_score_p50", econ["latency_ms"])
        self.assertIn("pet_score_p95", econ["latency_ms"])
        self.assertGreater(econ["rss_memory_mb"], 0.0)
        self.assertGreaterEqual(econ["hosting_economics"]["vps_monthly_usd"], 4.0)
        self.assertLessEqual(econ["hosting_economics"]["vps_monthly_usd"], 5.0)
        self.assertEqual(econ["hosting_economics"]["per_request_ml_cost_usd"], 0.0)
        self.assertIn("cv_audit", econ)
        self.assertTrue(econ["sqlite_wal"])

        r_copy = self.client.post(
            "/api/copy/polish",
            json={
                "pet_name": "Milo",
                "type_name": "Cat",
                "breed_name": "Domestic Short Hair",
                "age_months": 18,
                "state_name": "Penang",
                "prob_long_stay": 0.62,
                "top_needs": ["Core Vaccination"],
            },
        )
        self.assertEqual(r_copy.status_code, 200)
        cp = r_copy.json()
        self.assertEqual(cp["source"], "deterministic_ml_template")
        self.assertEqual(cp["cost_usd"], 0.0)
        self.assertIn("Milo", cp["headline_en"])
        self.assertIn("Milo", cp["headline_bm"])

    def test_08_spa_routes_and_api_404_isolation(self) -> None:
        if (DEFAULT_FRONTEND_DIST / "index.html").exists():
            for route in ("/", "/studio", "/donate", "/economics"):
                r = self.client.get(route)
                self.assertEqual(r.status_code, 200)
                self.assertIn("text/html", r.headers["content-type"])
                self.assertIn("FurFund Studio", r.text)
        r_miss = self.client.get("/api/does-not-exist")
        self.assertEqual(r_miss.status_code, 404)

    def test_09_live_ml_auto_detection_contract(self) -> None:
        """Verify seamless auto-switch to mode='live_ml' when production release bundle exists."""
        try:
            import onnx
            from onnx import TensorProto, helper
        except Exception:
            self.skipTest("onnx package not installed for synthetic ONNX export test")

        with tempfile.TemporaryDirectory() as td:
            art = Path(td) / "release"
            art.mkdir(parents=True, exist_ok=True)

            # 1) Minimal real LightGBM model trained on synthetic rows
            feats = ["Type", "Age", "Breed1", "Health", "Quantity", "PhotoAmt", "pawpularity_score", "desc_len", "Fee"]
            rng = np.random.default_rng(42)
            X = rng.normal(size=(120, len(feats))).astype(np.float32)
            y = (X[:, 5] < 0).astype(np.int32)
            dtrain = lgb.Dataset(X, label=y, feature_name=feats)
            booster = lgb.train({"objective": "binary", "verbose": -1, "num_leaves": 7}, dtrain, num_boost_round=8)
            booster.save_model(str(art / "lgbm_long_stay.txt"))

            # 2) JSON calibrator
            (art / "lgbm_long_stay_calibrator.json").write_text(
                json.dumps({"type": "isotonic", "x_thresholds": [0.0, 0.5, 1.0], "y_values": [0.05, 0.5, 0.95]}),
                encoding="utf-8",
            )

            # 3) Minimal valid ONNX vision model matching MODEL_CONTRACT.md I/O names & shapes
            inp = helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, [1, 3, 224, 224])
            out_paw = helper.make_tensor_value_info("pawpularity", TensorProto.FLOAT, [1, 1])
            out_diag = helper.make_tensor_value_info("diagnostics_logits", TensorProto.FLOAT, [1, 12])
            out_emb = helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [1, 16])

            # ReduceMean over H,W,C -> [1,1] for pawpularity, and simple constants/broadcasts for diag & emb
            node_mean = helper.make_node("ReduceMean", inputs=["pixel_values"], outputs=["m0"], axes=[1, 2, 3], keepdims=True)
            node_reshape_paw = helper.make_node("Reshape", inputs=["m0", "shape_1_1"], outputs=["paw_raw"])
            node_add_paw = helper.make_node("Add", inputs=["paw_raw", "bias_paw"], outputs=["pawpularity"])
            node_mul_diag = helper.make_node("Mul", inputs=["paw_raw", "w_diag"], outputs=["diagnostics_logits"])
            node_add_emb = helper.make_node("Add", inputs=["paw_raw", "w_emb"], outputs=["embedding"])

            inits = [
                helper.make_tensor("shape_1_1", TensorProto.INT64, [2], [1, 1]),
                helper.make_tensor("bias_paw", TensorProto.FLOAT, [1, 1], [55.0]),
                helper.make_tensor("w_diag", TensorProto.FLOAT, [1, 12], [0.2] * 12),
                helper.make_tensor("w_emb", TensorProto.FLOAT, [1, 16], [0.25] * 16),
            ]
            graph = helper.make_graph(
                [node_mean, node_reshape_paw, node_add_paw, node_mul_diag, node_add_emb],
                "tiny_pawpularity",
                [inp],
                [out_paw, out_diag, out_emb],
                initializer=inits,
            )
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
            onnx.save(model, str(art / "pawpularity_vision.onnx"))

            # 4) Catalog parquet + twin_index.npz + manifest.json
            cat_df = pd.DataFrame(
                [
                    {
                        "PetID": "live0001",
                        "RescuerID": "rescuer01",
                        "Name": "Bintang",
                        "Type": 1,
                        "TypeName": "Dog",
                        "Age": 24,
                        "Breed1": 307,
                        "BreedName": "Mixed Breed",
                        "Gender": 1,
                        "Color1": 2,
                        "ColorName": "Brown",
                        "MaturitySize": 2,
                        "FurLength": 1,
                        "Vaccinated": 3,
                        "Dewormed": 3,
                        "Sterilized": 3,
                        "Health": 1,
                        "Quantity": 1,
                        "Fee": 0.0,
                        "State": 41326,
                        "StateName": "Selangor",
                        "PhotoAmt": 1,
                        "Description": "Friendly dog.",
                        "primary_image_relpath": "",
                        "prob_long_stay": 0.68,
                        "pred_speed_class": 4,
                        "expected_stay_days": 110.0,
                        "est_monthly_care_rm": 200.0,
                        "funding_priority_score": 136.0,
                        "pawpularity_score": 41.0,
                        "modifiable_uplift_potential": 0.24,
                    }
                ]
            )
            cat_df.to_parquet(art / "shelter_catalog.parquet", index=False)
            np.savez(
                art / "twin_index.npz",
                embeddings=np.ones((1, 16), dtype=np.float16),
                pet_ids=np.array(["live0001"]),
            )
            (art / "manifest.json").write_text(
                json.dumps(
                    {
                        "version": "1.0.0",
                        "feature_names": feats,
                        "swapguard_passed": True,
                        "counterfactual_guard_passed": True,
                        "cv_metrics": {"roc_auc": 0.742, "pr_auc": 0.561, "brier": 0.168, "ece": 0.019},
                    }
                ),
                encoding="utf-8",
            )

            live_app = create_app(artifacts_dir=art, db_path=Path(td) / "live.db")
            lc = TestClient(live_app)
            h = lc.get("/health").json()
            self.assertEqual(h["mode"], "live_ml")
            self.assertTrue(h["model_loaded"])
            self.assertGreater(h["bundle_mb"], 0.0)

            sp = lc.post("/api/score/pet", json={"photo_amt": 0, "age": 24}).json()
            self.assertEqual(sp["mode"], "live_ml")
            self.assertGreater(len(sp["shap_contributions"]), 0)

            sphoto = lc.post(
                "/api/score/photo",
                files={"file": ("p.jpg", _make_sample_jpeg(), "image/jpeg")},
            ).json()
            self.assertEqual(sphoto["mode"], "live_ml")
            self.assertEqual(len(sphoto["shelter_twins"]), 1)
            self.assertEqual(sphoto["shelter_twins"][0]["pet_id"], "live0001")

            econ = lc.get("/api/metrics/economics").json()
            self.assertEqual(econ["mode"], "live_ml")
            self.assertTrue(econ["cv_audit"]["swapguard_passed"])
            self.assertAlmostEqual(econ["cv_audit"]["roc_auc"], 0.742, places=3)

    def test_10_live_release_bundle_parity_and_performance(self) -> None:
        """Integration audit against the production 11.83 MB release bundle when present on workstation."""
        release_dir = Path(r"D:\kaggle-petfinder-ai-fur-good\artifacts\release")
        manifest_path = release_dir / "manifest.json"
        if not manifest_path.exists():
            self.skipTest("Production release bundle not present at D:\\kaggle-petfinder-ai-fur-good\\artifacts\\release")

        with tempfile.TemporaryDirectory() as td:
            live_app = create_app(artifacts_dir=release_dir, db_path=Path(td) / "live_release.db")
            lc = TestClient(live_app)

            # 1) Health & bundle size
            h = lc.get("/health").json()
            self.assertEqual(h["mode"], "live_ml")
            self.assertTrue(h["model_loaded"])
            self.assertEqual(h["catalog_count"], 14993)
            self.assertGreater(h["bundle_mb"], 0.0)
            self.assertLess(h["bundle_mb"], 20.0)

            # 2) Exact full-feature parity check vs manifest.json & LightGBM booster
            engine = live_app.state.engine
            expected_feats = engine.manifest["feature_names"]
            self.assertGreaterEqual(len(expected_feats), 85)
            self.assertEqual(expected_feats, engine.lgb_long_stay.feature_name())
            sample_payload = {
                "name": "Kopi",
                "type": 1,
                "age": 24,
                "breed1": 307,
                "health": 2,
                "quantity": 1,
                "vaccinated": 3,
                "dewormed": 3,
                "sterilized": 3,
                "photo_amt": 0,
                "fee": 0.0,
                "description": "Needs help.",
            }
            feat_dict = engine._build_feature_dict(sample_payload)
            missing = [f for f in expected_feats if f not in feat_dict]
            self.assertEqual(missing, [], msg=f"Missing features vs manifest.json: {missing}")
            # When PhotoAmt == 0, vision features must be NaN (native LightGBM missing handling)
            self.assertTrue(np.isnan(feat_dict["pawpularity_score"]))
            self.assertTrue(np.isnan(feat_dict["photo_cv_sharpness"]))

            # Live /api/score/pet counterfactual uplift & latency (< 35 ms)
            score_req = {
                **sample_payload,
                "sim_photo_amt": 6,
                "sim_pawpularity_score": 72.0,
                "sim_resolve_unknown_medical": True,
                "sim_add_story_and_cta": True,
            }
            r_pet = lc.post("/api/score/pet", json=score_req)
            self.assertEqual(r_pet.status_code, 200)
            sp = r_pet.json()
            self.assertEqual(sp["mode"], "live_ml")
            self.assertLess(sp["latency_ms"], 35.0)
            self.assertLess(sp["counterfactual"]["simulated_prob"], sp["counterfactual"]["baseline_prob"])
            self.assertGreater(sp["counterfactual"]["risk_delta"], 0.05)

            # Friendly human-readable SHAP labels (no raw text_svd_N keys)
            for item in sp["shap_contributions"]:
                self.assertFalse(item["label"].startswith("Text Svd "))

            # 3) Warm /api/score/photo latency (< 80 ms) on a real PetFinder.my dataset image
            pets_res = lc.get("/api/catalog/pets?limit=5").json()
            sample_id = next((p["pet_id"] for p in pets_res["featured_examples"] if p["has_image"]), None)
            self.assertIsNotNone(sample_id)
            r_photo = lc.post("/api/score/photo", data={"sample_pet_id": sample_id, "auto_enhance": "false"})
            self.assertEqual(r_photo.status_code, 200)
            ph = r_photo.json()
            self.assertEqual(ph["mode"], "live_ml")
            self.assertLess(ph["latency_ms"], 80.0, msg=f"Warm ONNX photo latency too high: {ph['latency_ms']} ms")
            self.assertEqual(len(ph["diagnostics"]), 12)
            self.assertEqual(len(ph["shelter_twins"]), 3)

            # 4) Economics & verified manifest gates/metrics
            econ = lc.get("/api/metrics/economics").json()
            self.assertEqual(econ["mode"], "live_ml")
            audit = econ["cv_audit"]
            self.assertTrue(audit["swapguard_passed"])
            self.assertTrue(audit["counterfactual_guard_passed"])
            self.assertTrue(audit["pawpularity_swapguard_passed"])
            self.assertTrue(audit["rescuer_zero_leakage"])
            self.assertTrue(audit["all_gates_pass"])
            self.assertAlmostEqual(audit["roc_auc"], 0.77157, places=5)
            self.assertAlmostEqual(audit["qwk"], 0.40694, places=5)
            self.assertAlmostEqual(audit["pawpularity_rmse"], 18.53727, places=5)
            self.assertAlmostEqual(audit["immutable_roc_auc"], 0.73352, places=5)
            self.assertAlmostEqual(audit["modifiable_lift_roc_auc"], 0.03804, places=5)
            self.assertEqual(len(audit["modifiable_lift_roc_ci95"]), 2)
            self.assertAlmostEqual(audit["pawpularity_pearson_r"], 0.44059, places=5)
            self.assertIn("p50_ms", econ["cpu_benchmark"])


if __name__ == "__main__":
    unittest.main()

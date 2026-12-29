"""Comprehensive API contract, SSRF, fail-closed integrity, monotone sweep, and live release tests."""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from PIL import Image

from webapp.backend.config import (
    DEFAULT_FRONTEND_DIST,
    INFERENCE_TIMEOUT_SECONDS,
    MAX_UPLOAD_BYTES,
    PAWPULARITY_DIAGNOSTICS,
    REQUIRED_RELEASE_FILES,
    SPEED_CLASS_DAYS,
    estimate_monthly_care_rm,
)
from webapp.backend.main import create_app


def _make_sample_image(fmt: str = "JPEG", width: int = 240, height: int = 180) -> bytes:
    arr = np.full((height, width, 3), (95, 72, 54), dtype=np.uint8)
    arr[45:135, 65:175] = [185, 145, 110]
    arr[75:90, 95:110] = [25, 25, 25]
    arr[75:90, 130:145] = [25, 25, 25]
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    if fmt == "JPEG":
        img.save(buf, format="JPEG", quality=88)
    else:
        img.save(buf, format=fmt)
    return buf.getvalue()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_synthetic_release_bundle(art: Path) -> list[str]:
    """Create a complete 7-file synthetic release bundle with valid SHA256 digests and gates."""
    import onnx
    from onnx import TensorProto, helper

    art.mkdir(parents=True, exist_ok=True)
    feats = ["Type", "Age", "Breed1", "Health", "Quantity", "PhotoAmt", "has_photo", "pawpularity_score", "desc_len", "Fee"]
    rng = np.random.default_rng(42)
    X = rng.normal(size=(160, len(feats))).astype(np.float32)
    X[:, 5] = rng.integers(0, 8, size=160).astype(np.float32)
    X[:, 6] = (X[:, 5] > 0).astype(np.float32)
    y_bin = (X[:, 5] <= 1).astype(np.int32)
    y_reg = np.where(y_bin == 1, 3.6, 1.8).astype(np.float32)

    mono = [0, 0, 0, 0, 0, -1, -1, -1, -1, 0]
    dtrain_bin = lgb.Dataset(X, label=y_bin, feature_name=feats)
    booster_bin = lgb.train(
        {"objective": "binary", "verbose": -1, "num_leaves": 7, "monotone_constraints": mono},
        dtrain_bin,
        num_boost_round=10,
    )
    booster_bin.save_model(str(art / "lgbm_long_stay.txt"))

    dtrain_reg = lgb.Dataset(X, label=y_reg, feature_name=feats)
    booster_reg = lgb.train({"objective": "regression", "verbose": -1, "num_leaves": 7}, dtrain_reg, num_boost_round=10)
    booster_reg.save_model(str(art / "lgbm_adoption_speed.txt"))

    (art / "lgbm_long_stay_calibrator.json").write_text(
        json.dumps({"type": "platt", "coef": 1.0, "intercept": 0.0}),
        encoding="utf-8",
    )
    (art / "text_pipeline.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "vocab": {"friendly": 0, "dog": 1},
                "idf": [1.2, 1.1],
                "svd_components": [[0.5, 0.5]],
                "breed1_freq": {"307": 0.4},
                "state_freq": {"41326": 0.5},
                "vision_medians": {"pawpularity_score": 38.0},
            }
        ),
        encoding="utf-8",
    )

    inp = helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, [1, 3, 224, 224])
    out_paw = helper.make_tensor_value_info("pawpularity", TensorProto.FLOAT, [1, 1])
    out_diag = helper.make_tensor_value_info("diagnostics_logits", TensorProto.FLOAT, [1, 12])
    out_emb = helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [1, 16])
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
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), str(art / "pawpularity_vision.onnx"))

    cat_rows = [
        {
            "PetID": f"live000{i}",
            "RescuerID": "rescuer01",
            "Name": f"Bintang{i}",
            "Type": 1,
            "TypeName": "Dog",
            "Age": 24,
            "Breed1": 307,
            "Breed2": 0,
            "BreedName": "Mixed Breed",
            "Gender": 1,
            "Color1": 2,
            "Color2": 7,
            "Color3": 0,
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
            "PhotoAmt": 2,
            "VideoAmt": 0,
            "Description": "Friendly dog.",
            "primary_image_relpath": "",
            "prob_long_stay": 0.68 - 0.02 * i,
            "pred_speed_class": 4,
            "expected_stay_days": 150.0,
            "est_monthly_care_rm": 260.0,
            "funding_priority_score": 176.8,
            "pawpularity_score": 41.0,
            "modifiable_uplift_potential": 0.24,
        }
        for i in range(1, 5)
    ]
    pd.DataFrame(cat_rows).to_parquet(art / "shelter_catalog.parquet", index=False)
    np.savez(
        art / "twin_index.npz",
        embeddings=np.ones((4, 16), dtype=np.float16),
        pet_ids=np.array([f"live000{i}" for i in range(1, 5)]),
    )

    files_meta = {fn: {"sha256": _sha256(art / fn), "size_bytes": (art / fn).stat().st_size} for fn in REQUIRED_RELEASE_FILES}
    manifest = {
        "schema_version": "1.0.0",
        "feature_names": feats,
        "immutable_features": ["Type", "Age", "Breed1", "Health", "Quantity"],
        "modifiable_features": ["PhotoAmt", "has_photo", "pawpularity_score", "desc_len", "Fee"],
        "qwk_thresholds": [1.5, 2.0, 2.5, 3.0],
        "gates": {
            "rescuer_zero_leakage": True,
            "swapguard_pass": True,
            "counterfactual_guard_pass": True,
            "pawpularity_swapguard_pass": True,
            "all_gates_pass": True,
        },
        "cv_metrics": {
            "roc_auc": 0.742,
            "pr_auc": 0.561,
            "qwk": 0.401,
            "brier": 0.168,
            "ece": 0.019,
            "pawpularity_rmse": 18.5,
            "vision_eval_label": "Synthetic test vision CV",
        },
        "files": files_meta,
    }
    (art / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return feats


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
            require_live_ml=False,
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

        # Production readiness gate: FURFUND_REQUIRE_LIVE_ML=true MUST return HTTP 503 when not live_ml (P0-3)
        prod_app = create_app(
            artifacts_dir=self.empty_artifacts,
            db_path=self.tmp_path / "prod_unready.db",
            require_live_ml=True,
        )
        r_unready = TestClient(prod_app).get("/health")
        self.assertEqual(r_unready.status_code, 503)
        self.assertEqual(r_unready.json()["status"], "degraded_unready")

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
        # No fabricated clinical risk_reduction_pct on milestones (P0-6)
        for m in det["milestones"]:
            self.assertNotIn("risk_reduction_pct", m)
            self.assertIn("care_scope", m)
        self.assertGreater(len(det["shap_contributions"]), 0)
        self.assertIn("simpsons_paradox_note", det["counterfactual"])

        r_404 = self.client.get("/api/catalog/pets/nonexistent999")
        self.assertEqual(r_404.status_code, 404)

    def test_03_images_and_path_traversal_defense(self) -> None:
        for bad_id in ["../README.md", "..%2F..%2Fetc%2Fpasswd", "abc/def", "bad$id!", ".env"]:
            r = self.client.get(f"/api/images/{bad_id}")
            self.assertIn(r.status_code, (400, 404), msg=f"Path traversal not blocked for {bad_id}: {r.status_code}")

        r_zero = self.client.get("/api/catalog/pets?sort_by=photos_asc&limit=5")
        zero_pets = [p for p in r_zero.json()["items"] if p["photo_amt"] == 0]
        if zero_pets:
            r_svg = self.client.get(f"/api/images/{zero_pets[0]['pet_id']}")
            self.assertEqual(r_svg.status_code, 200)
            self.assertIn("image/svg+xml", r_svg.headers["content-type"])
            self.assertIn(b"NEEDS FIRST PHOTO", r_svg.content)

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
        self.assertLess(d["counterfactual"]["signed_change_pts"], 0.0)
        for immutable in ("Age", "Sterilized", "Breed1", "Health"):
            self.assertIn(immutable, d["counterfactual"]["immutable_locked"])
        self.assertGreater(len(d["shap_contributions"]), 5)

    def test_05_score_photo_auto_enhance_twins_and_size_limit(self) -> None:
        jpg = _make_sample_image("JPEG")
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
        self.assertGreater(len(d["shelter_twins"]), 0)
        self.assertLessEqual(len(d["shelter_twins"]), 3)

        # Reject > 8 MB uploads with HTTP 413
        oversized = b"\xff\xd8\xff" + b"0" * (MAX_UPLOAD_BYTES + 2048)
        r_big = self.client.post("/api/score/photo", files={"file": ("huge.jpg", oversized, "image/jpeg")})
        self.assertEqual(r_big.status_code, 413)

        # Reject invalid non-image bytes with HTTP 400
        r_bad = self.client.post("/api/score/photo", files={"file": ("bad.jpg", b"not an image", "image/jpeg")})
        self.assertEqual(r_bad.status_code, 400)

    def test_06_sqlite_wal_pledge_and_2pet_bundle_split_accounting(self) -> None:
        """Verify 2-pet RM 160 bundle atomically credits RM 80 / RM 80 and counts 2 pets (P1-2)."""
        iso_db = self.tmp_path / "bundle_split.db"
        iso_app = create_app(artifacts_dir=self.empty_artifacts, db_path=iso_db, require_live_ml=False)
        ic = TestClient(iso_app)

        pets = ic.get("/api/catalog/pets?limit=2").json()["items"]
        pet_a, pet_b = pets[0], pets[1]

        r_bundle = ic.post(
            "/api/campaigns/pledge",
            json={
                "pet_name": "Two-Pet Rescue Bundle",
                "milestone_id": "campaign_bundle",
                "milestone_label": "2-Pet Micro-Campaign Bundle",
                "amount_rm": 160.0,
                "donor_name": "Shelter Sponsor",
                "pledge_type": "campaign_bundle",
                "bundled_pet_ids": [pet_a["pet_id"], pet_b["pet_id"]],
            },
        )
        self.assertEqual(r_bundle.status_code, 200)
        rec = r_bundle.json()["receipt"]
        self.assertEqual(rec["verified_storage"], "sqlite_wal")
        self.assertEqual(len(rec["allocations"]), 2)
        self.assertEqual(rec["allocations"][0]["amount_rm"], 80.0)
        self.assertEqual(rec["allocations"][1]["amount_rm"], 80.0)

        camp = ic.get("/api/campaigns").json()
        self.assertTrue(camp["sqlite_wal"])
        self.assertAlmostEqual(camp["total_pledged_rm"], 160.0, places=2)
        self.assertEqual(camp["unique_pets_funded"], 2)

        # Confirm individual pet balances each received RM 80.00
        det_a = ic.get(f"/api/catalog/pets/{pet_a['pet_id']}").json()
        det_b = ic.get(f"/api/catalog/pets/{pet_b['pet_id']}").json()
        self.assertAlmostEqual(det_a["pet"]["funded_rm"], 80.0, places=2)
        self.assertAlmostEqual(det_b["pet"]["funded_rm"], 80.0, places=2)

        # Persistence across fresh app instance
        ic2 = TestClient(create_app(artifacts_dir=self.empty_artifacts, db_path=iso_db, require_live_ml=False))
        self.assertEqual(ic2.get("/api/campaigns").json()["unique_pets_funded"], 2)

    def test_07_economics_and_copy_polish(self) -> None:
        r = self.client.get("/api/metrics/economics")
        self.assertEqual(r.status_code, 200)
        econ = r.json()
        self.assertGreater(econ["rss_memory_mb"], 0.0)
        self.assertEqual(econ["hosting_economics"]["vps_monthly_usd"], 6.0)
        self.assertEqual(econ["hosting_economics"]["per_request_ml_cost_usd"], 0.0)
        # Zero fabricated ROI keys (P0-7)
        self.assertNotIn("roi_multiple", econ["hosting_economics"])
        self.assertNotIn("expected_monthly_fundraising_lift_rm", econ["hosting_economics"])
        # Missing manifest gates MUST report None (unknown), never True (P0-3)
        self.assertIsNone(econ["cv_audit"]["swapguard_passed"])
        self.assertIsNone(econ["cv_audit"]["all_gates_pass"])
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

    def test_09_live_ml_auto_detection_and_fail_closed_integrity(self) -> None:
        """Verify valid 7-file bundle loads live_ml, while ANY missing/corrupted file or failed gate fails closed (P0-3)."""
        try:
            import onnx  # noqa: F401
        except Exception:
            self.skipTest("onnx package not installed for synthetic ONNX export test")

        with tempfile.TemporaryDirectory() as td:
            art = Path(td) / "release"
            _build_synthetic_release_bundle(art)

            # A) Complete verified bundle -> mode='live_ml', health 200 even with require_live_ml=True
            live_app = create_app(artifacts_dir=art, db_path=Path(td) / "live.db", require_live_ml=True)
            lc = TestClient(live_app)
            h = lc.get("/health")
            self.assertEqual(h.status_code, 200)
            self.assertEqual(h.json()["mode"], "live_ml")
            self.assertTrue(h.json()["all_gates_pass"])

            # B) Corrupt one artifact digest -> MUST fail closed (demo_fallback + HTTP 503 when required)
            (art / "lgbm_long_stay_calibrator.json").write_text('{"type":"platt","coef":2.0,"intercept":0.0}', encoding="utf-8")
            bad_sha_app = create_app(artifacts_dir=art, db_path=Path(td) / "bad_sha.db", require_live_ml=True)
            r_sha = TestClient(bad_sha_app).get("/health")
            self.assertEqual(r_sha.status_code, 503)
            self.assertEqual(r_sha.json()["mode"], "demo_fallback")
            self.assertIn("SHA256 mismatch", r_sha.json()["reason"])

            # Restore valid bundle, then hide lgbm_adoption_speed.txt -> MUST fail closed
            _build_synthetic_release_bundle(art)
            (art / "lgbm_adoption_speed.txt").unlink()
            missing_app = create_app(artifacts_dir=art, db_path=Path(td) / "missing.db", require_live_ml=True)
            r_miss = TestClient(missing_app).get("/health")
            self.assertEqual(r_miss.status_code, 503)
            self.assertEqual(r_miss.json()["mode"], "demo_fallback")
            self.assertIn("missing files", r_miss.json()["reason"])

            # Restore valid bundle, then fail pawpularity_swapguard_pass while keeping manifest all_gates_pass=True
            _build_synthetic_release_bundle(art)
            m = json.loads((art / "manifest.json").read_text(encoding="utf-8"))
            m["gates"]["pawpularity_swapguard_pass"] = False
            m["gates"]["all_gates_pass"] = True
            (art / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
            bad_gate_app = create_app(artifacts_dir=art, db_path=Path(td) / "bad_gate.db", require_live_ml=True)
            r_gate = TestClient(bad_gate_app).get("/health")
            self.assertEqual(r_gate.status_code, 503)
            self.assertEqual(r_gate.json()["mode"], "demo_fallback")
            self.assertIs(r_gate.json()["all_gates_pass"], False)
            econ_gate = TestClient(bad_gate_app).get("/api/metrics/economics").json()
            self.assertIs(econ_gate["cv_audit"]["pawpularity_swapguard_passed"], False)
            self.assertIs(econ_gate["cv_audit"]["all_gates_pass"], False)

    def test_11_byok_ssrf_and_arbitrary_url_blocked(self) -> None:
        """SSRF & arbitrary outbound destinations MUST be rejected with HTTP 422 before sending credentials (P0-1)."""
        # Arbitrary base_url field (extra='forbid')
        r1 = self.client.post(
            "/api/copy/polish",
            json={"pet_name": "Kopi", "api_key": "sk-test", "base_url": "https://www.petfinder.my/"},
        )
        self.assertEqual(r1.status_code, 422)

        # Arbitrary api_base_url metadata SSRF attempt
        r2 = self.client.post(
            "/api/copy/polish",
            json={"pet_name": "Kopi", "api_key": "sk-test", "api_base_url": "http://169.254.169.254/latest/meta-data"},
        )
        self.assertEqual(r2.status_code, 422)

        # Non-allowlisted provider enum value
        r3 = self.client.post(
            "/api/copy/polish",
            json={"pet_name": "Kopi", "api_key": "sk-test", "provider": "petfinder_my"},
        )
        self.assertEqual(r3.status_code, 422)

    def test_12_monotone_photo_slider_sweep_and_isolation(self) -> None:
        """Sweeping sim_photo_amt across 0..8 MUST be monotonically non-increasing & never mutate quality (P0-5)."""
        probs = []
        for n_photos in range(0, 9):
            r = self.client.post(
                "/api/score/pet",
                json={
                    "name": "Kopi",
                    "type": 1,
                    "age": 24,
                    "breed1": 307,
                    "photo_amt": 2,
                    "pawpularity_score": 45.0,
                    "sim_photo_amt": n_photos,
                },
            )
            self.assertEqual(r.status_code, 200)
            cf = r.json()["counterfactual"]
            # Quality lever must NOT be touched when only sim_photo_amt was set
            self.assertNotIn("pawpularity_score", cf["modifiable_changes"])
            probs.append(cf["simulated_prob"])

        for i in range(len(probs) - 1):
            self.assertLessEqual(
                probs[i + 1],
                probs[i] + 1e-6,
                msg=f"Non-monotone photo sweep at {i}->{i+1}: {probs}",
            )

        # Lowering pawpularity below baseline must produce signed positive change (risk increase, never clamped to 0)
        r_worse = self.client.post(
            "/api/score/pet",
            json={
                "name": "Kopi",
                "type": 1,
                "age": 24,
                "breed1": 307,
                "photo_amt": 4,
                "pawpularity_score": 75.0,
                "sim_pawpularity_score": 25.0,
            },
        )
        self.assertEqual(r_worse.status_code, 200)
        self.assertGreater(r_worse.json()["counterfactual"]["signed_change_pts"], 0.0)

    def test_13_non_self_shelter_twins(self) -> None:
        """Scoring a catalog pet photo MUST exclude the source pet and return 3 distinct alternatives (P1-3)."""
        pets_res = self.client.get("/api/catalog/pets?limit=5").json()
        sample_id = next((p["pet_id"] for p in pets_res["featured_examples"] if p["has_image"]), None)
        if not sample_id:
            self.skipTest("No sample image on disk")

        r = self.client.post(
            "/api/score/photo",
            data={"sample_pet_id": sample_id, "exclude_pet_id": sample_id, "auto_enhance": "false"},
        )
        self.assertEqual(r.status_code, 200)
        twins = r.json()["shelter_twins"]
        self.assertEqual(len(twins), 3)
        twin_ids = [t["pet_id"] for t in twins]
        self.assertEqual(len(set(twin_ids)), 3)
        self.assertNotIn(sample_id, twin_ids)

    def test_14_upload_format_and_deadline_guards(self) -> None:
        """GIF and BMP uploads MUST be rejected (HTTP 415); PNG & WEBP accepted; 10s deadline returns 504 (P1-4)."""
        self.assertEqual(INFERENCE_TIMEOUT_SECONDS, 10.0)

        for bad_fmt, ext, mime in [("GIF", "gif", "image/gif"), ("BMP", "bmp", "image/bmp")]:
            raw = _make_sample_image(bad_fmt)
            r = self.client.post("/api/score/photo", files={"file": (f"pet.{ext}", raw, mime)})
            self.assertEqual(r.status_code, 415, msg=f"{bad_fmt} should be rejected with 415, got {r.status_code}")

        for ok_fmt, ext, mime in [("PNG", "png", "image/png"), ("WEBP", "webp", "image/webp")]:
            raw = _make_sample_image(ok_fmt)
            r = self.client.post("/api/score/photo", files={"file": (f"pet.{ext}", raw, mime)})
            self.assertEqual(r.status_code, 200, msg=f"{ok_fmt} should be accepted with 200, got {r.status_code}")

        # Verify bounded timeout returns HTTP 504 cleanly without unawaited coroutine warning
        def _fake_wait_for(coro, timeout=None):
            coro.close()
            raise TimeoutError()

        with patch("webapp.backend.main.asyncio.wait_for", side_effect=_fake_wait_for):
            r_to = self.client.post("/api/score/pet", json={"photo_amt": 2})
            self.assertEqual(r_to.status_code, 504)

    def test_15_canonical_care_cost_and_risk_per_rm_sorting(self) -> None:
        """Verify exact manifest.json/src/ml/config.py care cost & stay days parity (P1-1) and risk_per_rm sort."""
        self.assertEqual(SPEED_CLASS_DAYS, {0: 1.0, 1: 5.0, 2: 18.0, 3: 60.0, 4: 150.0})
        # Dog, Medium(2), Healthy(1), Qty 1, Unvaccinated(3), Undewormed(3), Unsterilized(3): 190 + 25 + 10 + 35 = 260.0
        self.assertEqual(estimate_monthly_care_rm(1, 2, 1, 1, 3, 3, 3), 260.0)
        # Cat, Small(1), Serious Injury(3), Qty 2, all confirmed(1): (110 + 320) * 1.55 = 666.5
        self.assertEqual(estimate_monthly_care_rm(2, 1, 3, 2, 1, 1, 1), 666.5)

        # Verify nested manifest.json["business_formulas"]["care_cost_rm"] overrides genuinely take effect
        custom_care_cfg = {
            "dog_base_by_size": {"1": 100.0, "2": 200.0, "3": 300.0, "4": 400.0},
            "cat_base_by_size": {"1": 80.0, "2": 100.0, "3": 120.0, "4": 140.0},
            "default_size": 3,
            "health_surcharge": {"1": 0.0, "2": 50.0, "3": 150.0},
            "preventive_monthly_amortized": {
                "unvaccinated_or_unknown": 40.0,
                "undewormed_or_unknown": 15.0,
                "unsterilized_or_unknown": 45.0,
            },
            "quantity_sublinear_factor": 0.5,
            "quantity_cap": 3,
        }
        # Dog with invalid size 0 -> default_size 3 (300) + health 2 (50) + all preventive (100) = 450;
        # Qty 5 capped at quantity_cap 3 -> scale = 1 + 0.5 * 2 = 2.0 -> 900.0
        self.assertEqual(estimate_monthly_care_rm(1, 0, 2, 5, 3, 3, 3, formulas=custom_care_cfg), 900.0)

        # Verify 0 discrepancies across ALL 14,993 rows of production shelter_catalog.parquet when present
        release_dir = Path(r"D:\kaggle-petfinder-ai-fur-good\artifacts\release")
        cat_path = release_dir / "shelter_catalog.parquet"
        man_path = release_dir / "manifest.json"
        if cat_path.exists() and man_path.exists():
            manifest = json.loads(man_path.read_text(encoding="utf-8"))
            bf = manifest["business_formulas"]
            care_cfg = bf["care_cost_rm"]
            df = pd.read_parquet(cat_path)
            self.assertEqual(len(df), 14993)
            recalc_rm = np.array(
                [
                    estimate_monthly_care_rm(int(t), int(ms), int(h), int(q), int(v), int(d), int(s), formulas=care_cfg)
                    for t, ms, h, q, v, d, s in zip(
                        df["Type"], df["MaturitySize"], df["Health"], df["Quantity"],
                        df["Vaccinated"], df["Dewormed"], df["Sterilized"],
                    )
                ],
                dtype=np.float64,
            )
            recalc_days = np.array([SPEED_CLASS_DAYS[int(c)] for c in df["pred_speed_class"]], dtype=np.float64)
            rm_mismatches = int(np.sum(np.abs(recalc_rm - df["est_monthly_care_rm"].to_numpy(dtype=np.float64)) > 1e-2))
            day_mismatches = int(np.sum(np.abs(recalc_days - df["expected_stay_days"].to_numpy(dtype=np.float64)) > 1e-2))
            self.assertEqual(rm_mismatches, 0, msg=f"Found {rm_mismatches} care-cost discrepancies vs shelter_catalog.parquet")
            self.assertEqual(day_mismatches, 0, msg=f"Found {day_mismatches} stay-day discrepancies vs shelter_catalog.parquet")

        r = self.client.get("/api/catalog/pets?sort_by=risk_per_rm&limit=10")
        self.assertEqual(r.status_code, 200)
        vals = [p["risk_per_100rm"] for p in r.json()["items"]]
        self.assertEqual(vals, sorted(vals, reverse=True))

    def test_10_live_release_bundle_parity_and_performance(self) -> None:
        """Integration audit against the production release bundle when present on workstation."""
        release_dir = Path(r"D:\kaggle-petfinder-ai-fur-good\artifacts\release")
        manifest_path = release_dir / "manifest.json"
        if not manifest_path.exists():
            self.skipTest("Production release bundle not present at D:\\kaggle-petfinder-ai-fur-good\\artifacts\\release")

        with tempfile.TemporaryDirectory() as td:
            live_app = create_app(artifacts_dir=release_dir, db_path=Path(td) / "live_release.db", require_live_ml=True)
            lc = TestClient(live_app)

            # 1) Fail-closed health & verified bundle
            h_resp = lc.get("/health")
            self.assertEqual(h_resp.status_code, 200, msg=f"Live release failed health gate: {h_resp.text}")
            h = h_resp.json()
            self.assertEqual(h["mode"], "live_ml")
            self.assertTrue(h["model_loaded"])
            self.assertTrue(h["all_gates_pass"])
            self.assertEqual(h["catalog_count"], 14993)
            self.assertLess(h["bundle_mb"], 20.0)

            # 2) Exact 87-feature order parity & pet_id hydration
            engine = live_app.state.engine
            expected_feats = engine.manifest["feature_names"]
            self.assertEqual(expected_feats, engine.lgb_long_stay.feature_name())
            self.assertEqual(expected_feats, engine.lgb_speed.feature_name())

            # Monotone photo slider sweep against REAL LightGBM model (P0-5)
            pets_res = lc.get("/api/catalog/pets?limit=5").json()
            sample_pet = next((p for p in pets_res["featured_examples"] if p["has_image"]), pets_res["items"][0])
            sweep_probs = []
            for k in range(0, 9):
                r_sw = lc.post("/api/score/pet", json={"pet_id": sample_pet["pet_id"], "sim_photo_amt": k})
                self.assertEqual(r_sw.status_code, 200)
                sweep_probs.append(r_sw.json()["counterfactual"]["simulated_prob"])
            for i in range(1, len(sweep_probs) - 1):
                self.assertLessEqual(
                    sweep_probs[i + 1],
                    sweep_probs[i] + 1e-6,
                    msg=f"Live LightGBM photo sweep non-monotone at {i}->{i+1}: {sweep_probs}",
                )

            # 3) Fast warm /api/score/pet (< 35 ms) & counterfactual risk drop
            r_pet = lc.post(
                "/api/score/pet",
                json={
                    "name": "Kopi",
                    "type": 1,
                    "age": 24,
                    "breed1": 307,
                    "health": 2,
                    "vaccinated": 3,
                    "dewormed": 3,
                    "sterilized": 3,
                    "photo_amt": 0,
                    "description": "Needs help.",
                    "sim_photo_amt": 6,
                    "sim_pawpularity_score": 72.0,
                    "sim_resolve_unknown_medical": True,
                    "sim_add_story_and_cta": True,
                },
            )
            self.assertEqual(r_pet.status_code, 200)
            sp = r_pet.json()
            self.assertEqual(sp["mode"], "live_ml")
            self.assertLess(sp["latency_ms"], 35.0)
            self.assertLess(sp["counterfactual"]["simulated_prob"], sp["counterfactual"]["baseline_prob"])

            # 4) Warm /api/score/photo (< 80 ms) + non-self 3 distinct shelter twins
            r_photo = lc.post(
                "/api/score/photo",
                data={"sample_pet_id": sample_pet["pet_id"], "auto_enhance": "false"},
            )
            self.assertEqual(r_photo.status_code, 200)
            ph = r_photo.json()
            self.assertEqual(ph["mode"], "live_ml")
            self.assertLess(ph["latency_ms"], 80.0)
            self.assertEqual(len(ph["diagnostics"]), 12)
            self.assertEqual(len(ph["shelter_twins"]), 3)
            self.assertNotIn(sample_pet["pet_id"], [t["pet_id"] for t in ph["shelter_twins"]])

            # 5) Verified manifest gates & metrics in /api/metrics/economics
            econ = lc.get("/api/metrics/economics").json()
            self.assertEqual(econ["mode"], "live_ml")
            audit = econ["cv_audit"]
            self.assertTrue(audit["swapguard_passed"])
            self.assertTrue(audit["counterfactual_guard_passed"])
            self.assertTrue(audit["pawpularity_swapguard_passed"])
            self.assertTrue(audit["rescuer_zero_leakage"])
            self.assertTrue(audit["all_gates_pass"])
            self.assertIsNotNone(audit["roc_auc"])
            self.assertIsNotNone(audit["qwk"])
            self.assertIsNotNone(audit["pawpularity_rmse"])
            self.assertIn("p50_ms", econ["cpu_benchmark"])

    def test_16_total_deadline_under_concurrency(self) -> None:
        """5 concurrent slow requests MUST all return HTTP 504 within ~1x deadline (never 2x queue + exec)."""
        import asyncio
        import time
        import httpx

        def _slow_score(_payload):
            time.sleep(0.75)
            return {}

        async def _run_five() -> tuple[list[int], float]:
            t0 = time.monotonic()
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
                resps = await asyncio.gather(
                    *[ac.post("/api/score/pet", json={"photo_amt": 2}) for _ in range(5)]
                )
            return [r.status_code for r in resps], time.monotonic() - t0

        with patch("webapp.backend.main.INFERENCE_TIMEOUT_SECONDS", 0.30), patch.object(
            self.app.state.engine, "score_pet", side_effect=_slow_score
        ):
            codes, elapsed = asyncio.run(_run_five())
        self.assertEqual(codes, [504, 504, 504, 504, 504])
        # Strictly bounded near 1x deadline (0.30s), nowhere near 2x (0.60s+)
        self.assertLess(elapsed, 0.55, msg=f"5 concurrent requests took {elapsed:.2f}s (> 1.8x deadline)")


if __name__ == "__main__":
    unittest.main()

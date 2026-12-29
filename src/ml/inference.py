"""Production CPU inference engine for FurFund Studio (ONNX + LightGBM + TreeSHAP + Twin Matching).

Zero PyTorch / GPU dependency at runtime. Loads exclusively from `FURFUND_ARTIFACTS_DIR`.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import cv2
import lightgbm as lgb
import numpy as np
import onnxruntime as ort
import psutil

from ml.config import (
    ALL_FEATURES,
    DEFAULT_RELEASE_DIR,
    DIAG_FEATURE_NAMES,
    FEATURE_LABELS,
    IMMUTABLE_FEATURES,
    OPENCV_FEATURE_NAMES,
    PAWPULARITY_DIAG_COLS,
    SPEED_CLASS_EXPECTED_DAYS,
    estimate_monthly_care_rm,
)
from ml.features import PureJsonTextPipeline, build_single_feature_vector
from ml.vision_preprocess import compute_opencv_photo_metrics, preprocess_bgr_for_onnx


class FurFundInferenceEngine:
    """Lightweight CPU inference bundle loader and real-time scorer."""

    def __init__(self, artifacts_dir: str | Path | None = None, num_threads: int = 4) -> None:
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir else DEFAULT_RELEASE_DIR
        self.manifest = json.loads((self.artifacts_dir / "manifest.json").read_text(encoding="utf-8"))

        self.feature_names: list[str] = list(self.manifest["feature_names"])
        self.immutable_set: set[str] = set(self.manifest["immutable_features"])
        self.qwk_thresholds: list[float] = list(self.manifest["qwk_thresholds"])

        self.text_pipeline = PureJsonTextPipeline.load_json(self.artifacts_dir / "text_pipeline.json")
        self.calibrator = json.loads(
            (self.artifacts_dir / "lgbm_long_stay_calibrator.json").read_text(encoding="utf-8")
        )

        self.lgb_bin = lgb.Booster(model_file=str(self.artifacts_dir / "lgbm_long_stay.txt"))
        self.lgb_reg = lgb.Booster(model_file=str(self.artifacts_dir / "lgbm_adoption_speed.txt"))

        so = ort.SessionOptions()
        so.intra_op_num_threads = num_threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.vision_sess = ort.InferenceSession(
            str(self.artifacts_dir / "pawpularity_vision.onnx"),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )

        twin_npz = np.load(self.artifacts_dir / "twin_index.npz")
        self.twin_pet_ids: np.ndarray = twin_npz["pet_ids"].astype(str)
        # Cast once to float32 in RAM (~1.5 MB for 6k x 64) for < 0.3 ms BLAS dot-product
        self.twin_embeddings: np.ndarray = twin_npz["embeddings"].astype(np.float32)
        self.twin_probs: np.ndarray = (
            twin_npz["prob_long_stay"].astype(np.float32)
            if "prob_long_stay" in twin_npz
            else np.zeros(len(self.twin_pet_ids), dtype=np.float32)
        )
        self.twin_types: np.ndarray = (
            twin_npz["pet_types"].astype(np.int8)
            if "pet_types" in twin_npz
            else np.zeros(len(self.twin_pet_ids), dtype=np.int8)
        )

    def _calibrate(self, raw_margin: float) -> float:
        cal_type = self.calibrator.get("type", "platt")
        if cal_type == "platt":
            z = float(
                np.clip(
                    self.calibrator["coef"] * raw_margin + self.calibrator["intercept"],
                    -30.0,
                    30.0,
                )
            )
            return float(1.0 / (1.0 + np.exp(-z)))
        # Piecewise-linear isotonic fallback
        xs = np.asarray(self.calibrator["x_thresholds"], dtype=float)
        ys = np.asarray(self.calibrator["y_values"], dtype=float)
        return float(np.clip(np.interp(raw_margin, xs, ys), 0.0, 1.0))

    def _speed_class(self, raw_speed: float) -> int:
        t0, t1, t2, t3 = self.qwk_thresholds
        if raw_speed < t0:
            return 0
        if raw_speed < t1:
            return 1
        if raw_speed < t2:
            return 2
        if raw_speed < t3:
            return 3
        return 4

    def score_pet(self, pet: dict[str, Any], simulate_counterfactual: bool = True) -> dict[str, Any]:
        """Score a single pet with calibrated risk, exact TreeSHAP, and constrained counterfactual uplift."""
        t0 = time.perf_counter()
        x = build_single_feature_vector(pet, self.text_pipeline).reshape(1, -1)

        raw_margin = float(self.lgb_bin.predict(x, raw_score=True, num_threads=1)[0])
        prob_ls = self._calibrate(raw_margin)
        raw_speed = float(self.lgb_reg.predict(x, num_threads=1)[0])
        pred_cls = self._speed_class(raw_speed)
        exp_days = float(SPEED_CLASS_EXPECTED_DAYS[pred_cls])

        shap_all = self.lgb_bin.predict(x, pred_contrib=True, num_threads=1)[0]
        shap_feats = shap_all[:-1]
        order = np.argsort(-np.abs(shap_feats))[:8]
        top_factors = []
        for idx in order:
            f = self.feature_names[int(idx)]
            val = x[0, int(idx)]
            top_factors.append(
                {
                    "feature": f,
                    "label": FEATURE_LABELS.get(f, f),
                    "group": "immutable" if f in self.immutable_set else "modifiable",
                    "shap_value": round(float(shap_feats[int(idx)]), 5),
                    "current_value": None if np.isnan(val) else round(float(val), 4),
                }
            )

        est_rm = estimate_monthly_care_rm(
            pet.get("Type", 1),
            pet.get("MaturitySize", 2),
            pet.get("Health", 1),
            pet.get("Quantity", 1),
            pet.get("Vaccinated", 3),
            pet.get("Dewormed", 3),
            pet.get("Sterilized", 3),
        )

        uplift_info = None
        if simulate_counterfactual:
            # Clone pet and modify ONLY modifiable listing levers (Immutable traits strictly locked!)
            cf_pet = dict(pet)
            cf_pet["PhotoAmt"] = max(float(pet.get("PhotoAmt", 0)), 6.0)
            cf_pet["has_name"] = 1
            cf_pet["medical_info_unknown_count"] = 0
            cf_pet["desc_len"] = max(float(x[0, self.feature_names.index("desc_len")]), 450.0)
            cf_pet["desc_word_count"] = max(float(x[0, self.feature_names.index("desc_word_count")]), 80.0)
            cf_pet["desc_has_medical_clarity"] = 1
            cf_pet["desc_has_personality_story"] = 1
            cf_pet["desc_has_adoption_cta"] = 1
            med = self.text_pipeline.vision_medians
            paw_t = max(62.0, float(med.get("pawpularity_score", 40.0)) + 20.0)
            cur_paw = pet.get("pawpularity_score")
            cf_pet["pawpularity_score"] = paw_t if cur_paw is None or np.isnan(float(cur_paw)) else max(float(cur_paw), paw_t)
            cf_pet["photo_blur_prob"] = 0.04
            cf_pet["photo_occlusion_prob"] = 0.06
            cf_pet["photo_eyes_prob"] = 0.88
            cf_pet["photo_face_prob"] = 0.92
            cf_pet["photo_cv_sharpness"] = 5.8
            x_cf = build_single_feature_vector(cf_pet, self.text_pipeline).reshape(1, -1)
            cf_prob = self._calibrate(float(self.lgb_bin.predict(x_cf, raw_score=True, num_threads=1)[0]))
            uplift_info = {
                "baseline_prob_long_stay": round(prob_ls, 5),
                "improved_prob_long_stay": round(cf_prob, 5),
                "risk_reduction": round(max(0.0, prob_ls - cf_prob), 5),
            }

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "prob_long_stay": round(prob_ls, 5),
            "pred_speed_class": pred_cls,
            "expected_stay_days": exp_days,
            "est_monthly_care_rm": est_rm,
            "funding_priority_score": round(prob_ls * est_rm, 2),
            "top_risk_factors": top_factors,
            "counterfactual_uplift": uplift_info,
            "latency_ms": latency_ms,
        }

    def match_shelter_twins(
        self,
        embedding: np.ndarray,
        top_k: int = 3,
        pet_type: int | None = None,
        exclude_pet_id: str | None = None,
    ) -> list[dict[str, Any]]:
        emb = embedding.reshape(-1).astype(np.float32)
        emb = emb / (float(np.linalg.norm(emb)) + 1e-8)
        sims = self.twin_embeddings @ emb
        if pet_type in (1, 2):
            sims = np.where(self.twin_types == pet_type, sims, -2.0)
        if exclude_pet_id:
            sims = np.where(self.twin_pet_ids == str(exclude_pet_id), -2.0, sims)
        k = min(top_k, len(sims))
        top_idx = np.argpartition(-sims, k - 1)[:k]
        top_idx = top_idx[np.argsort(-sims[top_idx])]
        return [
            {
                "pet_id": str(self.twin_pet_ids[i]),
                "cosine_similarity": round(float(sims[i]), 4),
                "prob_long_stay": round(float(self.twin_probs[i]), 4),
                "pet_type": int(self.twin_types[i]),
            }
            for i in top_idx
        ]

    def score_photo(
        self,
        image_input: bytes | np.ndarray,
        top_k_twins: int = 3,
        pet_type: int | None = None,
        exclude_pet_id: str | None = None,
    ) -> dict[str, Any]:
        """Score an uploaded shelter/pet photo via ONNX + OpenCV + High-Risk Shelter Twin matching."""
        t0 = time.perf_counter()
        if isinstance(image_input, (bytes, bytearray)):
            buf = np.frombuffer(image_input, dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError("Unable to decode image bytes.")
        else:
            bgr = image_input

        cv_vals = compute_opencv_photo_metrics(bgr)
        tensor = preprocess_bgr_for_onnx(bgr)[None, ...]
        paw_out, diag_logits, emb_out = self.vision_sess.run(None, {"pixel_values": tensor})
        paw_score = float(np.clip(paw_out.reshape(-1)[0], 0.0, 100.0))
        diag_probs = 1.0 / (1.0 + np.exp(-np.clip(diag_logits.reshape(-1), -30.0, 30.0)))
        emb = emb_out.reshape(-1)
        emb = emb / (float(np.linalg.norm(emb)) + 1e-8)

        twins = self.match_shelter_twins(
            emb, top_k=top_k_twins, pet_type=pet_type, exclude_pet_id=exclude_pet_id
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "pawpularity_score": round(paw_score, 2),
            "diagnostics": {
                col: round(float(p), 4) for col, p in zip(PAWPULARITY_DIAG_COLS, diag_probs.tolist())
            },
            "diagnostics_features": {
                col: round(float(p), 4) for col, p in zip(DIAG_FEATURE_NAMES, diag_probs.tolist())
            },
            "opencv_metrics": {
                col: round(float(v), 4) for col, v in zip(OPENCV_FEATURE_NAMES, cv_vals)
            },
            "embedding": emb.tolist(),
            "shelter_twins": twins,
            "latency_ms": latency_ms,
        }

    def benchmark_cpu(self, n_iters: int = 40) -> dict[str, float]:
        """Measure genuine CPU inference latency (p50/p95 ms) and process resident RAM (MB)."""
        sample_pet = {
            "Type": 1,
            "Name": "Kopi",
            "Age": 14,
            "Breed1": 307,
            "Breed2": 0,
            "Gender": 1,
            "Color1": 2,
            "Color2": 7,
            "Color3": 0,
            "MaturitySize": 2,
            "FurLength": 1,
            "Vaccinated": 3,
            "Dewormed": 3,
            "Sterilized": 2,
            "Health": 1,
            "Quantity": 1,
            "Fee": 0,
            "State": 41326,
            "VideoAmt": 0,
            "PhotoAmt": 1,
            "Description": "Friendly brown puppy rescued in Selangor, looking for a loving home.",
            "pawpularity_score": 32.5,
            "photo_blur_prob": 0.25,
            "photo_occlusion_prob": 0.30,
        }
        dummy_bgr = np.random.randint(0, 255, size=(320, 320, 3), dtype=np.uint8)

        # Warmup
        for _ in range(5):
            self.score_pet(sample_pet, simulate_counterfactual=True)
            self.score_photo(dummy_bgr, top_k_twins=3)

        pet_lat = []
        photo_lat = []
        for _ in range(n_iters):
            pet_lat.append(self.score_pet(sample_pet, simulate_counterfactual=True)["latency_ms"])
            photo_lat.append(self.score_photo(dummy_bgr, top_k_twins=3)["latency_ms"])

        rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
        total_p50 = float(np.median(pet_lat) + np.median(photo_lat))
        total_p95 = float(np.percentile(pet_lat, 95) + np.percentile(photo_lat, 95))
        return {
            "p50_ms": round(total_p50, 2),
            "p95_ms": round(total_p95, 2),
            "triage_shap_p50_ms": round(float(np.median(pet_lat)), 2),
            "triage_shap_p95_ms": round(float(np.percentile(pet_lat, 95)), 2),
            "vision_twin_p50_ms": round(float(np.median(photo_lat)), 2),
            "vision_twin_p95_ms": round(float(np.percentile(photo_lat, 95)), 2),
            "rss_ram_mb": round(rss_mb, 1),
        }

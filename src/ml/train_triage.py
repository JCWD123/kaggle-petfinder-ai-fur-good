#!/usr/bin/env python3
"""Train Model #1 (Immutable Baseline + Full Multimodal LightGBM Triage & AdoptionSpeed),
verify all 3 fail-closed gates, and export the complete < 20 MB production release bundle.

Run with CPU env (`D:\\minianaconda\\python.exe`) via `tools/gpuq.py --cpu`.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(ROOT / "eval"))

import eval_gate  # noqa: E402
from ml.config import (  # noqa: E402
    ADOPTION_DATA_DIR,
    ALL_FEATURES,
    DEFAULT_RELEASE_DIR,
    DIAG_FEATURE_NAMES,
    FEATURE_LABELS,
    FROZEN_RESCUER_FOLDS,
    IMMUTABLE_FEATURES,
    MODIFIABLE_FEATURES,
    MONOTONE_CONSTRAINTS_MAP,
    OPENCV_FEATURE_NAMES,
    SPEED_CLASS_EXPECTED_DAYS,
    VISION_BACKBONE_REPO,
    WORK_DIR,
    estimate_monthly_care_rm,
)
from ml.features import PureJsonTextPipeline, build_feature_frame, load_sentiment_table  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_platt(raw_margin: np.ndarray, coef: float, intercept: float) -> np.ndarray:
    z = np.clip(coef * raw_margin + intercept, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float64)


def fit_platt_calibrator(raw_margin: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
    lr = LogisticRegression(C=10.0, solver="lbfgs", max_iter=500)
    lr.fit(raw_margin.reshape(-1, 1), y_true.astype(int))
    coef = float(lr.coef_[0, 0])
    intercept = float(lr.intercept_[0])
    # Guard strict monotonicity
    if coef <= 0.0:
        coef = 1.0
        intercept = 0.0
    return {
        "type": "platt",
        "coef": round(coef, 6),
        "intercept": round(intercept, 6),
    }


def apply_qwk_thresholds(preds: np.ndarray, thresholds: list[float]) -> np.ndarray:
    t0, t1, t2, t3 = thresholds
    out = np.zeros(len(preds), dtype=int)
    out[preds >= t0] = 1
    out[preds >= t1] = 2
    out[preds >= t2] = 3
    out[preds >= t3] = 4
    return out


def fit_qwk_thresholds(y_true: np.ndarray, y_pred: np.ndarray) -> list[float]:
    """Fit ordinal cutoffs [t0, t1, t2, t3] strictly on training OOF to maximize QWK."""
    # Start from empirical quantile-matched cutoffs
    qs = np.cumsum(np.bincount(y_true.astype(int), minlength=5) / len(y_true))[:4]
    init = np.quantile(y_pred, qs).tolist()

    def loss(params: np.ndarray) -> float:
        p = np.sort(params)
        cls = apply_qwk_thresholds(y_pred, p.tolist())
        return -float(cohen_kappa_score(y_true, cls, weights="quadratic"))

    res = minimize(loss, np.array(init, dtype=float), method="Nelder-Mead", options={"maxiter": 400})
    best = np.sort(res.x)
    # Fallback to init if optimizer didn't improve
    if -loss(best) < -loss(np.array(init)):
        best = np.sort(np.array(init))
    return [round(float(x), 5) for x in best.tolist()]


def get_lgb_params(
    feature_names: list[str],
    objective: str,
    use_monotone: bool,
    seed: int = 2026,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "objective": objective,
        "metric": "binary_logloss" if objective == "binary" else "rmse",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 45,
        "subsample": 0.80,
        "subsample_freq": 1,
        "colsample_bytree": 0.72,
        "reg_alpha": 1.5,
        "reg_lambda": 5.0,
        "n_jobs": 8,
        "verbose": -1,
        "random_state": seed,
    }
    if use_monotone:
        mc = [int(MONOTONE_CONSTRAINTS_MAP.get(f, 0)) for f in feature_names]
        params["monotone_constraints"] = mc
        params["monotone_constraints_method"] = "advanced"
    return params


def train_lgb_booster(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    params: dict[str, Any],
    num_boost_round: int,
    X_va: pd.DataFrame | None = None,
    y_va: np.ndarray | None = None,
    early_stopping_rounds: int | None = None,
) -> lgb.Booster:
    dtr = lgb.Dataset(X_tr, label=y_tr, free_raw_data=False)
    valid_sets = [dtr]
    callbacks = []
    if X_va is not None and y_va is not None:
        dva = lgb.Dataset(X_va, label=y_va, reference=dtr, free_raw_data=False)
        valid_sets = [dva]
        if early_stopping_rounds:
            callbacks.append(lgb.early_stopping(early_stopping_rounds, verbose=False))
    return lgb.train(
        params,
        dtr,
        num_boost_round=num_boost_round,
        valid_sets=valid_sets,
        callbacks=callbacks,
    )


def build_counterfactual_improved_frame(X_val: pd.DataFrame, vision_medians: dict[str, float]) -> pd.DataFrame:
    """Hold ALL immutable features fixed and apply realistic modifiable listing improvements."""
    Xc = X_val.copy()
    Xc["PhotoAmt"] = np.maximum(Xc["PhotoAmt"].to_numpy(), 6.0)
    Xc["has_photo"] = 1.0
    Xc["has_name"] = 1.0
    Xc["medical_info_unknown_count"] = 0.0
    Xc["desc_len"] = np.maximum(Xc["desc_len"].to_numpy(), 450.0)
    Xc["desc_word_count"] = np.maximum(Xc["desc_word_count"].to_numpy(), 80.0)
    Xc["desc_has_medical_clarity"] = 1.0
    Xc["desc_has_personality_story"] = 1.0
    Xc["desc_has_adoption_cta"] = 1.0

    # Improve visual quality levers (fill NaN for 0-photo pets with improved studio photo targets)
    paw_target = max(62.0, float(vision_medians.get("pawpularity_score", 40.0)) + 20.0)
    Xc["pawpularity_score"] = np.where(
        np.isnan(Xc["pawpularity_score"]), paw_target, np.maximum(Xc["pawpularity_score"], paw_target)
    )
    Xc["photo_blur_prob"] = np.where(
        np.isnan(Xc["photo_blur_prob"]), 0.04, np.minimum(Xc["photo_blur_prob"], 0.04)
    )
    Xc["photo_occlusion_prob"] = np.where(
        np.isnan(Xc["photo_occlusion_prob"]), 0.06, np.minimum(Xc["photo_occlusion_prob"], 0.06)
    )
    Xc["photo_eyes_prob"] = np.where(
        np.isnan(Xc["photo_eyes_prob"]), 0.88, np.maximum(Xc["photo_eyes_prob"], 0.88)
    )
    Xc["photo_face_prob"] = np.where(
        np.isnan(Xc["photo_face_prob"]), 0.92, np.maximum(Xc["photo_face_prob"], 0.92)
    )
    Xc["photo_cv_sharpness"] = np.where(
        np.isnan(Xc["photo_cv_sharpness"]), 5.8, np.maximum(Xc["photo_cv_sharpness"], 5.8)
    )
    # Fill any other remaining NaN vision cols for 0-photo pets with training medians
    for col in DIAG_FEATURE_NAMES + OPENCV_FEATURE_NAMES:
        if Xc[col].isna().any():
            Xc[col] = Xc[col].fillna(float(vision_medians.get(col, 0.5)))
    return Xc


def format_top5_shap(
    shap_row: np.ndarray,
    feat_row: np.ndarray,
    feature_names: list[str],
    immutable_set: set[str],
) -> str:
    """Serialize exact LightGBM pred_contrib TreeSHAP top-5 factors per MODEL_CONTRACT.md §3."""
    # shap_row length = n_features + 1 (last element is bias)
    vals = shap_row[:-1]
    order = np.argsort(-np.abs(vals))[:5]
    items = []
    for idx in order:
        f = feature_names[int(idx)]
        cur = feat_row[int(idx)]
        cur_val: float | None = None if (isinstance(cur, (float, np.floating)) and np.isnan(cur)) else round(float(cur), 4)
        items.append(
            {
                "feature": f,
                "label": FEATURE_LABELS.get(f, f),
                "group": "immutable" if f in immutable_set else "modifiable",
                "shap_value": round(float(vals[int(idx)]), 5),
                "current_value": cur_val,
            }
        )
    return json.dumps(items, separators=(",", ":"))


def run_cv_experiment(
    df: pd.DataFrame,
    folds: np.ndarray,
    feature_names: list[str],
    use_monotone: bool,
    tag: str,
    compute_mod_swap: bool = False,
    compute_shap_and_uplift: bool = False,
    num_rounds_bin: int = 420,
    num_rounds_reg: int = 420,
) -> dict[str, Any]:
    """Strict 5-fold RescuerID GroupKFold CV with inner-fold calibration & QWK threshold fitting."""
    t0 = time.perf_counter()
    n = len(df)
    y_bin = (df["AdoptionSpeed"].to_numpy(dtype=int) == 4).astype(int)
    y_spd = df["AdoptionSpeed"].to_numpy(dtype=int)
    perm = eval_gate.get_within_fold_derangement(folds, seed=2026)

    oof_raw_margin = np.zeros(n, dtype=np.float64)
    oof_prob = np.zeros(n, dtype=np.float64)
    oof_prob_swapped = np.zeros(n, dtype=np.float64)
    oof_prob_mod_swapped = np.zeros(n, dtype=np.float64) if compute_mod_swap else None
    oof_spd_raw = np.zeros(n, dtype=np.float64)
    oof_spd_cls = np.zeros(n, dtype=int)
    oof_spd_cls_swapped = np.zeros(n, dtype=int)
    oof_top5_shap: list[str] = [""] * n
    oof_uplift = np.zeros(n, dtype=np.float64)

    immutable_set = set(IMMUTABLE_FEATURES)
    vision_all = ["pawpularity_score"] + DIAG_FEATURE_NAMES + OPENCV_FEATURE_NAMES
    best_iters_bin: list[int] = []
    best_iters_reg: list[int] = []

    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        tr_df = df.iloc[tr_idx].reset_index(drop=True)
        va_df = df.iloc[va_idx].reset_index(drop=True)

        # Fit TF-IDF, SVD, frequency maps strictly on outer training fold
        pipe = PureJsonTextPipeline(max_features=3500, svd_dim=24, seed=2026 + f).fit(
            tr_df, vision_cols=vision_all
        )
        X_tr_all = build_feature_frame(tr_df, pipe, use_ground_truth_sentiment=True)
        X_va_all = build_feature_frame(va_df, pipe, use_ground_truth_sentiment=True)

        X_tr = X_tr_all[feature_names]
        X_va = X_va_all[feature_names]
        y_tr_bin = y_bin[tr_idx]
        y_tr_spd = y_spd[tr_idx]

        # Inner rescuer-grouped holdout (1 of the 4 training folds) for early stopping,
        # Platt calibration, and QWK cutoffs — ZERO leakage from outer val fold `f`!
        inner_fold_id = (f + 1) % 5
        tr_folds = folds[tr_idx]
        in_tr_mask = tr_folds != inner_fold_id
        in_va_mask = tr_folds == inner_fold_id

        p_bin = get_lgb_params(feature_names, objective="binary", use_monotone=use_monotone, seed=2026 + f)
        p_reg = get_lgb_params(feature_names, objective="regression", use_monotone=use_monotone, seed=3026 + f)

        inner_bin = train_lgb_booster(
            X_tr.iloc[in_tr_mask], y_tr_bin[in_tr_mask], p_bin,
            num_boost_round=num_rounds_bin,
            X_va=X_tr.iloc[in_va_mask], y_va=y_tr_bin[in_va_mask],
            early_stopping_rounds=45,
        )
        inner_reg = train_lgb_booster(
            X_tr.iloc[in_tr_mask], y_tr_spd[in_tr_mask].astype(np.float32), p_reg,
            num_boost_round=num_rounds_reg,
            X_va=X_tr.iloc[in_va_mask], y_va=y_tr_spd[in_va_mask].astype(np.float32),
            early_stopping_rounds=45,
        )
        bi_bin = max(80, int(inner_bin.best_iteration))
        bi_reg = max(80, int(inner_reg.best_iteration))
        best_iters_bin.append(bi_bin)
        best_iters_reg.append(bi_reg)

        # Fit Platt calibrator & QWK cutoffs strictly on inner holdout predictions
        in_va_margin = inner_bin.predict(X_tr.iloc[in_va_mask], raw_score=True)
        cal = fit_platt_calibrator(in_va_margin, y_tr_bin[in_va_mask])
        in_va_spd = inner_reg.predict(X_tr.iloc[in_va_mask])
        qwk_t = fit_qwk_thresholds(y_tr_spd[in_va_mask], in_va_spd)

        # Refit fold models on ALL 4 training folds using inner-selected iteration count
        model_bin = train_lgb_booster(X_tr, y_tr_bin, p_bin, num_boost_round=bi_bin)
        model_reg = train_lgb_booster(X_tr, y_tr_spd.astype(np.float32), p_reg, num_boost_round=bi_reg)

        # Normal OOF predictions
        va_margin = model_bin.predict(X_va, raw_score=True)
        va_prob = apply_platt(va_margin, cal["coef"], cal["intercept"])
        va_spd_raw = model_reg.predict(X_va)
        va_spd_cls = apply_qwk_thresholds(va_spd_raw, qwk_t)

        oof_raw_margin[va_idx] = va_margin
        oof_prob[va_idx] = va_prob
        oof_spd_raw[va_idx] = va_spd_raw
        oof_spd_cls[va_idx] = va_spd_cls

        # Gate 2: Genuine input-permuted SwapGuard (within-fold derangement of X_va rows)
        # Map global perm[va_idx] -> local position in va_idx
        global_to_local = {int(g): loc for loc, g in enumerate(va_idx)}
        local_perm = np.array([global_to_local[int(perm[g])] for g in va_idx], dtype=int)
        X_va_swap = X_va.iloc[local_perm].reset_index(drop=True)
        sw_margin = model_bin.predict(X_va_swap, raw_score=True)
        oof_prob_swapped[va_idx] = apply_platt(sw_margin, cal["coef"], cal["intercept"])
        oof_spd_cls_swapped[va_idx] = apply_qwk_thresholds(model_reg.predict(X_va_swap), qwk_t)

        # Gate 3: Modifiable-only derangement (keep IMMUTABLE fixed, swap MODIFIABLE)
        if compute_mod_swap and oof_prob_mod_swapped is not None:
            X_va_mod_swap = X_va.copy().reset_index(drop=True)
            mod_cols_present = [c for c in MODIFIABLE_FEATURES if c in X_va_mod_swap.columns]
            X_va_mod_swap[mod_cols_present] = X_va[mod_cols_present].iloc[local_perm].to_numpy()
            msw_margin = model_bin.predict(X_va_mod_swap, raw_score=True)
            oof_prob_mod_swapped[va_idx] = apply_platt(msw_margin, cal["coef"], cal["intercept"])

        # Exact OOF TreeSHAP + OOF Counterfactual Uplift Potential
        if compute_shap_and_uplift:
            shap_vals = model_bin.predict(X_va, pred_contrib=True)
            X_va_np = X_va.to_numpy(dtype=np.float32)
            for loc, g_idx in enumerate(va_idx):
                oof_top5_shap[int(g_idx)] = format_top5_shap(
                    shap_vals[loc], X_va_np[loc], feature_names, immutable_set
                )
            X_cf = build_counterfactual_improved_frame(X_va, pipe.vision_medians)
            cf_margin = model_bin.predict(X_cf, raw_score=True)
            cf_prob = apply_platt(cf_margin, cal["coef"], cal["intercept"])
            oof_uplift[va_idx] = np.maximum(0.0, va_prob - cf_prob)

    oof_df = pd.DataFrame(
        {
            "PetID": df["PetID"].astype(str),
            "fold": folds,
            "prob_long_stay": oof_prob,
            "pred_speed_class": oof_spd_cls,
            "prob_long_stay_swapped": oof_prob_swapped,
            "pred_speed_class_swapped": oof_spd_cls_swapped,
            "raw_margin": oof_raw_margin,
            "pred_speed_raw": oof_spd_raw,
        }
    )
    if compute_mod_swap and oof_prob_mod_swapped is not None:
        oof_df["prob_long_stay_mod_swapped"] = oof_prob_mod_swapped
    if compute_shap_and_uplift:
        oof_df["top_risk_factors_json"] = oof_top5_shap
        oof_df["modifiable_uplift_potential"] = np.round(oof_uplift, 5)

    roc = float(roc_auc_score(y_bin, oof_prob))
    pr = float(average_precision_score(y_bin, oof_prob))
    brier = float(brier_score_loss(y_bin, oof_prob))
    ece = eval_gate.compute_ece(y_bin, oof_prob)
    qwk = float(cohen_kappa_score(y_spd, oof_spd_cls, weights="quadratic"))
    wall_s = time.perf_counter() - t0
    print(
        f"[{tag}] ROC-AUC={roc:.5f} PR-AUC={pr:.5f} QWK={qwk:.5f} "
        f"Brier={brier:.5f} ECE={ece:.5f} iters_bin={best_iters_bin} ({wall_s:.1f}s)",
        flush=True,
    )
    return {
        "oof_df": oof_df,
        "best_iters_bin": best_iters_bin,
        "best_iters_reg": best_iters_reg,
        "wall_s": round(wall_s, 2),
    }


def main() -> int:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_RELEASE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load datasets and frozen folds
    folds_df = pd.read_csv(FROZEN_RESCUER_FOLDS)
    eval_gate.verify_rescuer_folds(folds_df)

    train_df = pd.read_csv(ADOPTION_DATA_DIR / "train" / "train.csv")
    train_df["PetID"] = train_df["PetID"].astype(str)
    folds_df["PetID"] = folds_df["PetID"].astype(str)

    # Merge strictly in frozen fold order
    df = folds_df[["PetID", "fold"]].merge(train_df, on="PetID", validate="one_to_one")
    assert len(df) == 14993

    # Merge Sentiment JSON + Cross-Dataset ONNX Vision/OpenCV features
    sent_df = load_sentiment_table(df["PetID"].tolist(), ADOPTION_DATA_DIR)
    vis_path = WORK_DIR / "ap_vision_features.parquet"
    if not vis_path.exists():
        raise FileNotFoundError(f"Missing extracted vision features: {vis_path}. Run export_vision_and_extract.py first.")
    vis_df = pd.read_parquet(vis_path)
    vis_df["PetID"] = vis_df["PetID"].astype(str)

    df = df.merge(sent_df, on="PetID", validate="one_to_one")
    df = df.merge(vis_df, on="PetID", validate="one_to_one")
    folds = df["fold"].to_numpy(dtype=int)

    # 2. Experiment A: Immutable-Only Baseline (23 features)
    imm_res = run_cv_experiment(
        df=df,
        folds=folds,
        feature_names=IMMUTABLE_FEATURES,
        use_monotone=False,
        tag="immutable_baseline",
        compute_mod_swap=False,
        compute_shap_and_uplift=False,
    )
    imm_oof_path = WORK_DIR / "oof_immutable.parquet"
    imm_res["oof_df"].to_parquet(imm_oof_path, index=False)

    # 3. Experiment B: Full Multimodal (87 features, monotone-constrained modifiable levers)
    full_res = run_cv_experiment(
        df=df,
        folds=folds,
        feature_names=ALL_FEATURES,
        use_monotone=True,
        tag="full_multimodal_monotone",
        compute_mod_swap=True,
        compute_shap_and_uplift=True,
    )
    full_oof_path = WORK_DIR / "oof_full.parquet"
    full_res["oof_df"].to_parquet(full_oof_path, index=False)

    # 4. Run all 3 fail-closed evaluation gates
    gate_imm = eval_gate.evaluate_petfinder_oof(imm_res["oof_df"], folds_df=folds_df)
    gate_full = eval_gate.evaluate_petfinder_oof(
        full_res["oof_df"], folds_df=folds_df, immutable_oof_df=imm_res["oof_df"]
    )
    print("\n=== GATE AUDIT: FULL MULTIMODAL vs IMMUTABLE BASELINE ===")
    print(json.dumps(gate_full, indent=2))
    if not gate_full["all_gates_pass"]:
        raise RuntimeError("Full multimodal model failed eval/eval_gate.py fail-closed gates!")

    # 5. Train final production models on all 14,993 pets using CV-median iterations
    print("\n[export_bundle] Fitting final production models & release artifacts...")
    vision_all = ["pawpularity_score"] + DIAG_FEATURE_NAMES + OPENCV_FEATURE_NAMES
    prod_pipe = PureJsonTextPipeline(max_features=3500, svd_dim=24, seed=2026).fit(
        df, vision_cols=vision_all
    )
    text_pipe_path = DEFAULT_RELEASE_DIR / "text_pipeline.json"
    prod_pipe.save_json(text_pipe_path)

    X_full = build_feature_frame(df, prod_pipe, use_ground_truth_sentiment=True)[ALL_FEATURES]
    y_bin_all = (df["AdoptionSpeed"].to_numpy(dtype=int) == 4).astype(int)
    y_spd_all = df["AdoptionSpeed"].to_numpy(dtype=np.float32)

    final_rounds_bin = int(round(float(np.median(full_res["best_iters_bin"]))))
    final_rounds_reg = int(round(float(np.median(full_res["best_iters_reg"]))))

    prod_bin = train_lgb_booster(
        X_full, y_bin_all,
        get_lgb_params(ALL_FEATURES, objective="binary", use_monotone=True, seed=2026),
        num_boost_round=final_rounds_bin,
    )
    prod_reg = train_lgb_booster(
        X_full, y_spd_all,
        get_lgb_params(ALL_FEATURES, objective="regression", use_monotone=True, seed=3026),
        num_boost_round=final_rounds_reg,
    )

    lgbm_bin_path = DEFAULT_RELEASE_DIR / "lgbm_long_stay.txt"
    lgbm_reg_path = DEFAULT_RELEASE_DIR / "lgbm_adoption_speed.txt"
    prod_bin.save_model(str(lgbm_bin_path))
    prod_reg.save_model(str(lgbm_reg_path))

    # Production calibrator & QWK cutoffs fitted strictly on 5-fold OOF (never in-sample!)
    oof_full_df = full_res["oof_df"]
    prod_cal = fit_platt_calibrator(
        oof_full_df["raw_margin"].to_numpy(dtype=np.float64), y_bin_all
    )
    cal_path = DEFAULT_RELEASE_DIR / "lgbm_long_stay_calibrator.json"
    cal_path.write_text(json.dumps(prod_cal, indent=2), encoding="utf-8")

    prod_qwk_thresholds = fit_qwk_thresholds(
        y_spd_all.astype(int), oof_full_df["pred_speed_raw"].to_numpy(dtype=np.float64)
    )

    # 6. Build shelter_catalog.parquet (all 14,993 pets, strictly OOF predictions!)
    breeds = pd.read_csv(ADOPTION_DATA_DIR / "breed_labels.csv").set_index("BreedID")["BreedName"].to_dict()
    colors = pd.read_csv(ADOPTION_DATA_DIR / "color_labels.csv").set_index("ColorID")["ColorName"].to_dict()
    states = pd.read_csv(ADOPTION_DATA_DIR / "state_labels.csv").set_index("StateID")["StateName"].to_dict()

    est_rm = [
        estimate_monthly_care_rm(t, ms, h, q, v, d, s)
        for t, ms, h, q, v, d, s in zip(
            df["Type"], df["MaturitySize"], df["Health"], df["Quantity"],
            df["Vaccinated"], df["Dewormed"], df["Sterilized"],
        )
    ]
    prob_ls = oof_full_df["prob_long_stay"].to_numpy(dtype=np.float32)
    pred_cls = oof_full_df["pred_speed_class"].to_numpy(dtype=np.int32)
    exp_days = np.array([SPEED_CLASS_EXPECTED_DAYS[int(c)] for c in pred_cls], dtype=np.float32)
    est_rm_arr = np.array(est_rm, dtype=np.float32)
    priority = np.round(prob_ls * est_rm_arr, 2)

    catalog = pd.DataFrame(
        {
            "PetID": df["PetID"].astype(str),
            "RescuerID": df["RescuerID"].astype(str),
            "Name": df["Name"].fillna("").astype(str),
            "Type": df["Type"].astype(np.int32),
            "TypeName": np.where(df["Type"] == 1, "Dog", "Cat"),
            "Age": df["Age"].astype(np.int32),
            "Breed1": df["Breed1"].astype(np.int32),
            "BreedName": [str(breeds.get(int(b), "Mixed Breed")) for b in df["Breed1"]],
            "Gender": df["Gender"].astype(np.int32),
            "Color1": df["Color1"].astype(np.int32),
            "ColorName": [str(colors.get(int(c), "Unknown")) for c in df["Color1"]],
            "MaturitySize": df["MaturitySize"].astype(np.int32),
            "FurLength": df["FurLength"].astype(np.int32),
            "Vaccinated": df["Vaccinated"].astype(np.int32),
            "Dewormed": df["Dewormed"].astype(np.int32),
            "Sterilized": df["Sterilized"].astype(np.int32),
            "Health": df["Health"].astype(np.int32),
            "Quantity": df["Quantity"].astype(np.int32),
            "Fee": df["Fee"].astype(np.int32),
            "State": df["State"].astype(np.int32),
            "StateName": [str(states.get(int(s), "Malaysia")) for s in df["State"]],
            "PhotoAmt": df["PhotoAmt"].astype(np.int32),
            "Description": df["Description"].fillna("").astype(str),
            "primary_image_relpath": df["primary_image_relpath"].fillna("").astype(str),
            "prob_long_stay": np.round(prob_ls, 5),
            "pred_speed_class": pred_cls,
            "expected_stay_days": exp_days,
            "est_monthly_care_rm": est_rm_arr,
            "funding_priority_score": priority,
            "pawpularity_score": np.round(df["pawpularity_score"].to_numpy(dtype=np.float32), 2),
            "photo_blur_prob": np.round(df["photo_blur_prob"].to_numpy(dtype=np.float32), 4),
            "photo_occlusion_prob": np.round(df["photo_occlusion_prob"].to_numpy(dtype=np.float32), 4),
            "photo_eyes_prob": np.round(df["photo_eyes_prob"].to_numpy(dtype=np.float32), 4),
            "photo_face_prob": np.round(df["photo_face_prob"].to_numpy(dtype=np.float32), 4),
            "photo_near_prob": np.round(df["photo_near_prob"].to_numpy(dtype=np.float32), 4),
            "photo_cv_sharpness": np.round(df["photo_cv_sharpness"].to_numpy(dtype=np.float32), 3),
            "photo_cv_brightness": np.round(df["photo_cv_brightness"].to_numpy(dtype=np.float32), 3),
            "top_risk_factors_json": oof_full_df["top_risk_factors_json"].astype(str),
            "modifiable_uplift_potential": oof_full_df["modifiable_uplift_potential"].to_numpy(dtype=np.float32),
        }
    )
    catalog_path = DEFAULT_RELEASE_DIR / "shelter_catalog.parquet"
    catalog.to_parquet(catalog_path, index=False, compression="zstd", compression_level=9)

    # 7. Build twin_index.npz (high-risk pets with primary images for Shelter-Twin cosine matching)
    emb_npz = np.load(WORK_DIR / "ap_embeddings.npz")
    emb_pids = emb_npz["pet_ids"].astype(str)
    emb_has = emb_npz["has_image"].astype(bool)
    emb_mat = emb_npz["embeddings"].astype(np.float16)

    # Map PetID -> OOF prob_long_stay and Type
    prob_map = dict(zip(catalog["PetID"], catalog["prob_long_stay"]))
    type_map = dict(zip(catalog["PetID"], catalog["Type"]))
    probs_aligned = np.array([prob_map.get(pid, 0.0) for pid in emb_pids], dtype=np.float32)
    types_aligned = np.array([type_map.get(pid, 1) for pid in emb_pids], dtype=np.int8)

    # Include high-risk pets (prob_long_stay >= 0.30) with valid photos (~5,500+ pets, < 1 MB!)
    hr_mask = emb_has & (probs_aligned >= 0.30)
    twin_path = DEFAULT_RELEASE_DIR / "twin_index.npz"
    np.savez_compressed(
        twin_path,
        pet_ids=emb_pids[hr_mask],
        embeddings=emb_mat[hr_mask],
        prob_long_stay=probs_aligned[hr_mask],
        pet_types=types_aligned[hr_mask],
    )
    print(f"[export_bundle] twin_index.npz: {int(hr_mask.sum())} high-risk pets, dim={emb_mat.shape[1]}, {twin_path.stat().st_size/1e6:.2f} MB")

    # 8. Evaluate Pawpularity OOF gate + run live CPU benchmark + write manifest.json
    paw_oof_path = WORK_DIR / "oof_pawpularity.parquet"
    gate_paw = eval_gate.evaluate_pawpularity_oof(pd.read_parquet(paw_oof_path))

    # Write preliminary manifest so inference engine can load and benchmark it
    bundle_files = [
        "pawpularity_vision.onnx",
        "lgbm_long_stay.txt",
        "lgbm_long_stay_calibrator.json",
        "lgbm_adoption_speed.txt",
        "text_pipeline.json",
        "shelter_catalog.parquet",
        "twin_index.npz",
    ]
    file_meta = {}
    total_bytes = 0
    for fn in bundle_files:
        p = DEFAULT_RELEASE_DIR / fn
        sz = p.stat().st_size
        total_bytes += sz
        file_meta[fn] = {
            "size_bytes": sz,
            "size_mb": round(sz / (1024 * 1024), 4),
            "sha256": sha256_file(p),
        }

    manifest: dict[str, Any] = {
        "schema_version": "1.0.0",
        "model_version": "furfund-ml-v1",
        "vision_backbone": VISION_BACKBONE_REPO,
        "vision_license": "Apache-2.0",
        "feature_names": ALL_FEATURES,
        "immutable_features": IMMUTABLE_FEATURES,
        "modifiable_features": MODIFIABLE_FEATURES,
        "monotonic_constraints": MONOTONE_CONSTRAINTS_MAP,
        "qwk_thresholds": prod_qwk_thresholds,
        "catalog_count": int(len(catalog)),
        "twin_index_count": int(hr_mask.sum()),
        "cv_metrics": {
            "roc_auc": gate_full["metrics"]["roc_auc"],
            "pr_auc": gate_full["metrics"]["pr_auc"],
            "qwk": gate_full["metrics"]["qwk"],
            "brier": gate_full["metrics"]["brier"],
            "ece": gate_full["metrics"]["ece"],
            "immutable_roc_auc": gate_full["gate3_counterfactual_guard"]["immutable_roc_auc"],
            "modifiable_lift_roc_auc": gate_full["gate3_counterfactual_guard"]["modifiable_lift_roc_auc"],
            "modifiable_lift_roc_ci95": gate_full["gate3_counterfactual_guard"]["modifiable_lift_roc_ci95"],
            "pawpularity_rmse": gate_paw["metrics"]["rmse"],
            "pawpularity_pearson_r": gate_paw["metrics"]["pearson_r"],
            "diag_mean_auc": gate_paw["metrics"]["diag_mean_roc_auc"],
            "diag_roc_auc": gate_paw["metrics"]["diag_roc_auc"],
        },
        "gates": {
            "rescuer_zero_leakage": True,
            "swapguard_pass": bool(gate_full["gate2_swapguard"]["pass"]),
            "counterfactual_guard_pass": bool(gate_full["gate3_counterfactual_guard"]["pass"]),
            "pawpularity_swapguard_pass": bool(gate_paw["gate2_swapguard"]["pass"]),
            "all_gates_pass": bool(gate_full["all_gates_pass"] and gate_paw["all_gates_pass"]),
        },
        "files": file_meta,
        "cpu_benchmark": {},
    }
    manifest_path = DEFAULT_RELEASE_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Live CPU latency & RAM benchmark using FurFundInferenceEngine
    from ml.inference import FurFundInferenceEngine

    engine = FurFundInferenceEngine(DEFAULT_RELEASE_DIR)
    bench = engine.benchmark_cpu(n_iters=40)
    total_bytes_with_manifest = total_bytes + manifest_path.stat().st_size
    bench["bundle_mb"] = round(total_bytes_with_manifest / (1024 * 1024), 3)
    manifest["cpu_benchmark"] = bench
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Save experiment summaries for tools/record.py
    exp_summary = {
        "immutable": {"gate": gate_imm, "wall_s": imm_res["wall_s"]},
        "full": {"gate": gate_full, "wall_s": full_res["wall_s"]},
        "pawpularity": {"gate": gate_paw},
        "benchmark": bench,
    }
    (WORK_DIR / "triage_train_summary.json").write_text(json.dumps(exp_summary, indent=2), encoding="utf-8")

    print("\n=== RELEASE BUNDLE SUMMARY ===")
    for fn, fm in file_meta.items():
        print(f"  {fn:34s} {fm['size_mb']:7.3f} MB")
    print(f"  {'manifest.json':34s} {manifest_path.stat().st_size/(1024*1024):7.4f} MB")
    print(f"  TOTAL BUNDLE SIZE                  {bench['bundle_mb']:7.3f} MB (limit < 20.0 MB)")
    print(f"  CPU BENCHMARK: {json.dumps(bench)}")
    if bench["bundle_mb"] >= 20.0:
        raise RuntimeError(f"Release bundle exceeded 20 MB budget: {bench['bundle_mb']} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

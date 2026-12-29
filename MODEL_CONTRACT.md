# FurFund Studio — Shared ML & WebApp Artifact Contract (`MODEL_CONTRACT.md`)

> Single source of truth connecting **`pf-ml-models`** (producer) and **`pf-webapp`** (consumer) across parallel worktrees. Both branches MUST adhere strictly to these paths, schemas, and I/O specifications.

---

## 1. Artifact Directory Resolution
- Environment variable: `FURFUND_ARTIFACTS_DIR`
- Default path: `<repo_root>/artifacts/release`
- External read-only Kaggle dataset path (never copied into Git/worktrees):
  - `PETFINDER_DATA_DIR` (default `D:\kaggle-data\petfinder-ai-fur-good`)
  - Subdirs: `petfinder-adoption-prediction/` and `petfinder-pawpularity-score/`

---

## 2. Production Model Bundle (`<FURFUND_ARTIFACTS_DIR>/`, Target Total `< 20 MB`)

| File | Produced By | Target Size | Exact Contract |
| :--- | :--- | :--- | :--- |
| `manifest.json` | `pf-ml-models` | `< 10 KB` | Model versions, SHA256s, exact feature order (`feature_names`), `immutable_features`, `modifiable_features`, monotonic constraints, frozen CV metrics (`roc_auc`, `pr_auc`, `qwk`, `brier`, `ece`, `pawpularity_rmse`, `diag_mean_auc`), SwapGuard & CounterfactualGuard pass booleans, measured CPU benchmark (`p50_ms`, `p95_ms`, `bundle_mb`). |
| `pawpularity_vision.onnx` | `pf-ml-models` | `< 10 MB` | Distilled/lightweight multi-task vision model trained on `petfinder-pawpularity-score` (5-fold OOF validated).<br>**Input**: `pixel_values`, shape `[B, 3, 224, 224]`, `float32`, RGB ImageNet-normalized (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).<br>**Outputs**:<br>1. `pawpularity` `[B, 1]` (`float32`, raw or `[0, 100]` clamped score)<br>2. `diagnostics_logits` `[B, 12]` (`float32`, sigmoid -> probabilities for `["Subject Focus","Eyes","Face","Near","Action","Accessory","Group","Collage","Human","Occlusion","Info","Blur"]`)<br>3. `embedding` `[B, D]` (`float32`, L2-normalized compact visual embedding, `D <= 128`, used for Shelter-Twin cosine matching!). |
| `lgbm_long_stay.txt` | `pf-ml-models` | `< 4 MB` | LightGBM native text model predicting `P(AdoptionSpeed == 4)` (supports exact C++ `pred_contrib=True` TreeSHAP in `< 2 ms` on CPU!). |
| `lgbm_long_stay_calibrator.json` | `pf-ml-models` | `< 20 KB` | Fold-validated isotonic / Platt calibration mapping (piecewise-linear `x_thresholds`, `y_values` or logistic `coef`, `intercept` — pure JSON, zero pickle insecurity!). |
| `lgbm_adoption_speed.txt` | `pf-ml-models` | `< 4 MB` | LightGBM ordinal/regression model predicting continuous `AdoptionSpeed` + fold-fitted QWK cutoffs stored in `manifest.json` (`qwk_thresholds: [t0, t1, t2, t3]`). |
| `text_pipeline.json` (or `.onnx` + vocab JSON) | `pf-ml-models` | `< 3 MB` | Lightweight vocabulary/IDF/SVD projection + bilingual EN/BM keyword extractors (`has_medical_detail`, `has_personality_cues`, `has_contact_cta`, `desc_len`, `word_count`, `sentiment_proxy`) — pure JSON/numpy arrays (no unsafe `pickle` if avoidable, or explicit joblib fallback). |
| `shelter_catalog.parquet` | `pf-ml-models` | `< 8 MB` | Precomputed PetFinder.my showcase & triage catalog (all 14,993 training pets with OOF predictions — never in-sample overfit scores!). |
| `twin_index.npz` | `pf-ml-models` | `< 6 MB` | Normalized embeddings (`float16`, shape `[N_high_risk, D]`) + `pet_ids` array for `< 2 ms` Shelter-Twin cosine matching in "Glow-Up for Charity". |

---

## 3. `shelter_catalog.parquet` Required Columns
- Identifiers & display: `PetID`, `RescuerID`, `Name`, `Type` (`1=Dog, 2=Cat`), `TypeName`, `Age` (months), `Breed1`, `BreedName`, `Gender`, `Color1`, `ColorName`, `MaturitySize`, `FurLength`, `Vaccinated`, `Dewormed`, `Sterilized`, `Health`, `Quantity`, `Fee`, `State`, `StateName`, `PhotoAmt`, `Description`, `primary_image_relpath` (relative to `PETFINDER_DATA_DIR`, e.g. `petfinder-adoption-prediction/train_images/<PetID>-1.jpg` or empty string).
- ML OOF predictions (strictly out-of-fold from `frozen_rescuer_folds.csv`):
  - `prob_long_stay` (`float`, calibrated `[0, 1]`)
  - `pred_speed_class` (`int`, `0..4`)
  - `expected_stay_days` (`float`, mapped expected days to adoption)
  - `est_monthly_care_rm` (`float`, transparent RM care-cost baseline)
  - `funding_priority_score` (`float`, `prob_long_stay * est_monthly_care_rm`)
  - `pawpularity_score` (`float`, `0..100` from `pawpularity_vision.onnx`, or `NaN` if 0 photos)
  - `photo_blur_prob`, `photo_occlusion_prob`, `photo_eyes_prob`, `photo_face_prob`, `photo_near_prob`, `photo_cv_sharpness`, `photo_cv_brightness`
  - `top_risk_factors_json` (JSON list of top-5 exact TreeSHAP `{feature, label, group: "immutable"|"modifiable", shap_value, current_value}`)
  - `modifiable_uplift_potential` (`float`, simulated drop in `prob_long_stay` if modifiable listing flaws are fixed)

---

## 4. Strict Immutable vs. Modifiable Feature Split (Anti-Simpson's-Paradox Guard)
To ensure causal/domain rigor in the Counterfactual Uplift Studio (accounting for the Stage-1 EDA **Age–Sterilization Simpson's Paradox**):
- **Immutable Pet Traits (Held FIXED during counterfactual simulation)**:
  `Type`, `Age`, `Breed1`, `Breed2`, `is_mixed_breed`, `Gender`, `Color1`, `Color2`, `Color3`, `MaturitySize`, `FurLength`, `Health`, `Quantity`, `State`, plus actual `Sterilized` / `Vaccinated` / `Dewormed` clinical status when already known (`1` or `2`).
- **Modifiable Listing Factors (Perturbable in Counterfactual Studio)**:
  - `PhotoAmt` (0 -> 4–7 photos; strongest EDA lever: 62.5% -> 17.4% long-stay rate!)
  - `pawpularity_score` + ONNX photo diagnostics (`Blur`, `Occlusion`, `Eyes`, `Face`, `Near`) + OpenCV photo brightness/sharpness/contrast
  - `desc_len`, `desc_word_count`, `desc_has_medical_clarity`, `desc_has_personality_story`, `desc_has_adoption_cta`, text SVD components
  - `medical_info_unknown_count` (resolving `NotSure (3)` -> confirmed status in listing)
  - `Fee` (reasonable transparent RM fee framing vs missing/unexplained fee)

---

## 5. FastAPI Endpoints (`pf-webapp`)
- `GET /health` -> `{status, model_loaded, mode: "live_ml"|"demo_fallback", catalog_count, bundle_mb, uptime_s}`
- `GET /api/catalog/rescuers` -> top shelters/rescuers with pet counts, avg long-stay risk, total monthly RM budget at risk
- `GET /api/catalog/pets` -> paginated/filtered triage queue (`rescuer_id`, `state`, `pet_type`, `min_risk`, `sort_by`, `limit`, `offset`)
- `GET /api/catalog/pets/{pet_id}` -> full pet record + live SHAP breakdown + counterfactual recommendations + itemized milestones
- `GET /api/images/{pet_id}` -> serves resized/cached thumbnail from `PETFINDER_DATA_DIR` (with clean placeholder SVG if pet has 0 photos; strict path-traversal guard!)
- `POST /api/score/pet` -> runs real-time LightGBM + calibrator + `pred_contrib` TreeSHAP + constrained counterfactual uplift simulation on custom/edited pet fields (returns `latency_ms`)
- `POST /api/score/photo` -> runs real-time `pawpularity_vision.onnx` + OpenCV diagnostics on uploaded image (`<= 8 MB`), optional auto-enhance preview (brightness/contrast/crop), before/after score delta, and top-3 **High-Risk Shelter Twins** via `twin_index.npz` cosine similarity!
- `GET /api/campaigns` & `POST /api/campaigns/pledge` -> SQLite WAL persistent itemized milestone pledges & campaign bundles + transparent impact receipt payload
- `GET /api/metrics/economics` -> live measured inference latency (`p50`/`p95` ms), RSS memory (`MB`), model bundle size (`MB`), VPS hosting cost math (`$4–$5/mo` vs `$0/req`), frozen CV & SwapGuard audit summary from `manifest.json`.

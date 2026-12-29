# FurFund Studio: Zero-GPU Multimodal ML Fundraising Workbench for PetFinder.my Shelters

![FurFund Studio Cover](assets/cover_image_16x9.png)

**Deliverables & Links**
- **Live Working WebApp**: [LIVE_DEMO_URL]
- **Public Reproducible Kaggle Notebook**: [KAGGLE_NOTEBOOK_URL]
- **3-Minute Demo Video**: [DEMO_VIDEO_URL]
- **Open-Source Repository**: [GITHUB_REPO_URL]

---

## 1. Problem & Impact / Viability (30%)

Online animal-welfare fundraising suffers from a severe **visibility-to-need inversion**. Across `14,993` PetFinder.my shelter listings from `5,595` rescuers (`petfinder-adoption-prediction`), **`27.99%`** remain unadopted past 100 days (`AdoptionSpeed == 4`). The animals costing shelters the most in boarding and veterinary bills—adult pets aged 13–36 months (**`42.82%`** long-stay), adolescents 7–12 months (**`42.61%`**), seriously injured pets (**`41.18%`**), litters of 5+ (**`37.92%`**), minor injuries (**`35.55%`**), and mixed-breed dogs (**`34.22%`**)—are routinely overshadowed by puppies with crisp portraits. Crucially, our empirical analysis uncovers a massive, actionable listing lever: moving from `0` photos (**`62.46%`** long-stay) to `7+` photos (**`17.43%`**) cuts long-stay risk by **`3.6×`**.

![Empirical Shelter Diagnosis and Age-Sterilization Simpson's Paradox](assets/eda_invisible_pets_and_simpsons_paradox.png)

Rather than shipping a static "Donate Now" page or a fragile LLM prompt wrapper, **FurFund Studio** translates multimodal ML into **three coupled fundraising loops** built directly around Malaysian shelter economics:

1. **Loop 1 — Shelter Triage & Itemized Micro-Campaign Bundles (`/`)**: Ranks every shelter's "Invisible Pet Funding Queue" by *Calibrated Long-Stay Risk × Projected Malaysian RM Monthly Care Cost*, letting rescuers bundle urgent pets into atomic SQLite WAL micro-campaigns in two clicks.
2. **Loop 2 — Counterfactual Uplift & Zero-Cost Photo Clinic (`/studio`)**: Combines an exact C++ TreeSHAP risk waterfall, constrained monotone counterfactual sliders, and a live CPU ONNX **Photo Clinic** (12 visual diagnostics + one-click exposure/contrast/crop polish + before/after ML rescore) with bilingual **English / Bahasa Melayu** PNG/SVG shareable donation cards.
3. **Loop 3 — Donor Micro-Sponsor & Glow-Up for Charity (`/donate`)**: Replaces vague donations with itemized Malaysian RM care bills (`RM 25` Deworming, `RM 80` Vaccination, `RM 150` Spay/Neuter, `RM 180` 30-Day Boarding) issuing transparent impact receipts—paired with **Glow-Up for Charity**, where everyday pet owners score their own pet's photo for free, create a collectible card, and optionally pledge `RM 5–10` to unlock HD download and sponsor one of 3 visually matched, non-self **High-Risk Shelter Twins**.

---

## 2. Data Science & Modeling Rigor (30%)

FurFund Studio couples two official PetFinder.my Kaggle datasets under strict zero-leakage validation (`eval/eval_gate.py`):

- **Age–Sterilization Simpson's Paradox & Causal Hygiene**: Globally, `Sterilized == Yes` listings exhibit `41.63%` long-stay risk versus `21.40%` for `Sterilized == No`—an apparent `+20.2 pp` penalty driven by **age confounding** (`mean Age = 22.5m` vs. `6.0m`, dominated by 0–3m puppies/kittens at `15.96%`). Naive observational counterfactuals would absurdly recommend *against* sterilization. FurFund Studio prevents this by separating **23 immutable biological/clinical traits** (locked fixed during simulation) from **64 modifiable listing and visual levers**, reinforced by **15 domain monotonic constraints** in LightGBM (`PhotoAmt: -1`, `pawpularity_score: -1`, `photo_blur_prob: +1`, `medical_info_unknown_count: +1`).
- **Model #2 — Multi-Task Vision Scorer (`WinKawaks/vit-tiny-patch16-224`, Apache-2.0)**: Trained on `petfinder-pawpularity-score` (`9,912` images) across frozen 5-fold StratifiedKFold (`eval/frozen_pawpularity_folds.csv`). To eliminate outer-fold peeking, each fold selects its checkpoint strictly on a **12% stratified inner-validation split**, then exports to a **`5.901 MB`** dynamic INT8 (`QUInt8`) ONNX model outputting `pawpularity`, 12 diagnostic probabilities, and a 128-d L2-normalized Shelter-Twin embedding. At production `B=1` CPU inference (`0.00000000` normal-vs-SwapGuard arm parity diff):
  - **Deployed 5-fold INT8 ONNX OOF**: RMSE **`18.82208`**, MAE **`13.9838`**, R² **`0.16443`**, Pearson `r` **`0.43576`**, 12-diagnostic mean ROC-AUC **`0.87044`**, **SwapGuard PASS** (`r = 0.00453`, `swap_rmse = 23.72443`).
  - **Reference 5-fold PyTorch FP32 OOF**: RMSE **`18.63939`**, Pearson `r` **`0.44338`**, 12-diagnostic mean ROC-AUC **`0.87387`**, **SwapGuard PASS** (`r = 0.00381`)—confirming just `+0.18269` RMSE quantization cost for a 4× smaller CPU model.
- **Model #1 — 87-Feature Monotone Multimodal LightGBM**: Trained on `petfinder-adoption-prediction` (`14,993` pets, `5,595` rescuers) using a frozen 5-fold `RescuerID` StratifiedGroupKFold (`eval/frozen_rescuer_folds.csv`, **`0` leaked rescuers**). All text TF-IDF/24-dim SVD projections, frequency maps, Platt calibration, and QWK cutoffs are fit strictly inside training folds (pure JSON, zero unsafe pickle).

![ML Rigor, Calibration, and Monotone Counterfactual Verification](assets/ml_oof_lift_calibration_and_monotone.png)

| Evaluation Arm (Frozen 5-Fold `RescuerID` SGKF) | ROC-AUC | PR-AUC | QWK | Brier | ECE | Fail-Closed Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Full 87-Feat Monotone Multimodal** | **0.77077** | **0.55879** | **0.40331** | **0.16349** | **0.00905** | **ALL 5 GATES PASS** |
| **Live Sentiment Surrogate** *(zero Google NLP JSON)* | **0.76962** | — | **0.40230** | — | — | Serving parity `-0.00115` AUC |
| **Immutable-Only 23-Feat Baseline** | `0.73352` | `0.50721` | `0.36174` | `0.17344` | `0.00730` | SwapGuard PASS (`0.51111`) |
| **Modifiable Feature Lift (`Full − Immutable`)** | **`+0.03724`** | **`+0.05158`** | `+0.04157` | `-0.00995` | — | 95% CI ROC `[+0.02639, +0.04631]` · PR `[+0.03508, +0.06739]` |
| **Gate 2 — Global SwapGuard** *(deranged features)* | `0.50668` | — | `0.01535` | — | — | **PASS** (`<= 0.53` AUC, `<= 0.03` QWK) |
| **Gate 3 — CounterfactualGuard** *(modifiable swapped)* | `0.66258` | — | — | — | — | **PASS** (`<= 0.73352 + 0.005`) |

---

## 3. Functionality, UX & Security Hygiene (20%)

Designed editorial-first (`DESIGN.md`), FurFund Studio rejects dark-purple "AI slop" in favor of a warm Malaysian animal-welfare studio aesthetic (`#FAF7F2` archival paper, `#C85A32` rescue terracotta, `#1F6F54` funding trust green) responsive down to `390px` mobile viewports.

![Shelter Triage Queue](assets/01_shelter_triage.png)

- **3-Click Zero-Upload Judge Proofing**: Every tab ships preloaded with real PetFinder.my shelter pets and thumbnails so judges can run Triage -> TreeSHAP & Counterfactual Sliders -> Live ONNX Photo Clinic (`assets/02_uplift_photo_studio.png`) -> EN/BM Donation Card Export -> Non-Self Shelter Twin Match (`assets/03_donate_glowup_twins.png`, retrieving from `5,310` high-risk embeddings in `twin_index.npz`) in three clicks without uploading files.
- **Training-Serving Parity & Security Guardrails**: The FastAPI backend mirrors `src/ml/` byte-for-byte on OpenCV preprocessing, ONNX normalization, Malaysian RM care-cost formulas, and expected stay days. Startup runs fail-closed SHA256 verification across all 7 model artifacts and all 5 manifest gates (`FURFUND_REQUIRE_LIVE_ML=true` returns HTTP `503` if anything is tampered). Optional BYOK copy polishing uses a strict **5-provider HTTPS allowlist** (`OpenAI`, `OpenRouter`, `Groq`, `DeepSeek`, `Google Gemini`) to eliminate SSRF, while deterministic EN/BM templates keep core UX 100% functional at `$0` key cost. Image uploads enforce JPEG/PNG/WEBP magic-byte validation, `8 MB` size caps, `25MP` decompression-bomb limits, path-traversal guards, and a `10s` inference SLA deadline. Zero live scraping of `petfinder.my` exists anywhere.

---

## 4. Operating Cost & Budget Deployment Award (10%)

Shelters cannot sustain GPU instances or per-request LLM bills. FurFund Studio serves **all ML models locally on CPU** inside one Dockerized `FastAPI + ONNX Runtime + LightGBM + SQLite WAL + React SPA` process with **zero PyTorch runtime** and **zero external database servers**:

![Budget Deployment Bundle, CPU Latency, and Unit Economics](assets/unit_economics_and_architecture.png)

- **Compact Release Bundle**: **`12.396 MB`** total across 7 SHA256-verified files (`pawpularity_vision.onnx` `5.901 MB`, `shelter_catalog.parquet` `3.597 MB`, `lgbm_long_stay.txt` `0.976 MB`, `text_pipeline.json` `0.751 MB`, `twin_index.npz` `0.633 MB`, `lgbm_adoption_speed.txt` `0.530 MB`, `lgbm_long_stay_calibrator.json` `<0.001 MB`) plus `manifest.json`.
- **Measured CPU Performance**: Standalone end-to-end CPU benchmark achieves **`26.77 ms` p50 / `31.61 ms` p95** (`3.54 ms` Triage + exact TreeSHAP; `23.22 ms` INT8 ONNX + OpenCV + Shelter Twins) at **`226.5 MB` process RSS**.
- **Transparent Break-Even Economics**: Hosted on a single **`$6/mo`** 1 vCPU / 1 GiB DigitalOcean CPU VPS (`RM 26.70/mo` at `4.45 MYR/USD`, with an optional `--target standalone-spaces` Hugging Face Spaces Docker build), marginal ML inference cost is **`$0.00/request`**. At Malaysia's standard `3%` payment-processing fee, each `RM 25` deworming micro-gift nets `RM 24.25`—meaning FurFund Studio **breaks even after just `2` net `RM 25` gifts/month** (`RM 48.50 > RM 26.70`), delivering a **96.7% operating cost reduction** versus a `~$180/mo` cloud LLM wrapper at 5,000 listings/month. Judges can inspect live measured latency, RSS, and editable ROI assumptions directly on `/economics` (`assets/04_ml_rigor_economics.png`).

---

## 5. Open-Source Licensing & Reproducibility (10%)

Every model weight, runtime, and UI component is 100% open-source compatible for direct shelter adoption: `WinKawaks/vit-tiny-patch16-224` (`Apache-2.0`), ONNX Runtime (`MIT`), LightGBM (`MIT`), FastAPI/React/Tailwind (`MIT`), and NumPy/SciPy/scikit-learn/OpenCV/Pillow (`BSD`/`Apache-2.0`). The public Kaggle Notebook auto-detects Kaggle dataset mounts and reproduces all EDA findings, frozen fold audits, model training/INT8 export, 3-gate `eval_gate.py` verification, monotone TreeSHAP checks, and unit-economics math end-to-end, backed by automated regression tests (`tests/`) and a two-step Nginx + Let's Encrypt Certbot HTTPS deployment pack (`deploy/VPS_DEPLOY.md`) for continuous shelter operation.

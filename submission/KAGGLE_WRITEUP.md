# FurFund Studio: Zero-GPU Multimodal ML Fundraising Workbench for PetFinder.my Shelters

![FurFund Studio Cover](assets/cover_image_16x9.png)

**Deliverables & Links**
- **Live Working WebApp**: [https://petfinder.medai-zjgsu.cn](https://petfinder.medai-zjgsu.cn)
- **Public Reproducible Kaggle Notebook**: [https://www.kaggle.com/code/birdinfuture/furfund-studio-petfinder-ai-fur-good](https://www.kaggle.com/code/birdinfuture/furfund-studio-petfinder-ai-fur-good)
- **Demo Video (`<= 3` min)**: [https://petfinder.medai-zjgsu.cn/demo/furfund_studio_demo.mp4](https://petfinder.medai-zjgsu.cn/demo/furfund_studio_demo.mp4)
- **Open-Source Repository**: [https://github.com/JCWD123/kaggle-petfinder-ai-fur-good](https://github.com/JCWD123/kaggle-petfinder-ai-fur-good)

---

## 1. Problem & Impact / Viability (30%)

Online shelter fundraising suffers from a severe **visibility-to-need inversion**. Across `14,993` PetFinder.my shelter listings from `5,595` rescuers (`petfinder-adoption-prediction`), **`27.99%`** remain unadopted past 100 days (`AdoptionSpeed == 4`). Animals carrying the steepest ongoing boarding and veterinary costs—adults aged 13–36 months (**`42.82%`** long-stay), adolescents 7–12 months (**`42.61%`**), seriously injured pets (**`41.18%`**), litters of 5+ (**`37.92%`**), minor injuries (**`35.55%`**), and mixed-breed dogs (**`34.22%`**)—are routinely overshadowed by young puppies (`18.46%` average across all 0–3m pets). Empirically, listings with `7+` photos exhibit a **`17.43%`** long-stay rate versus **`62.46%`** for `0`-photo listings—a **`3.6×` observational disparity** (comparing distinct listings, not randomized causal proof) that highlights an actionable presentation gap.

![Empirical Shelter Diagnosis and Age-Sterilization Confounding](assets/eda_invisible_pets_and_simpsons_paradox.png)

Moving beyond static "Donate Now" pages or thin LLM wrappers, **FurFund Studio** operationalizes multimodal ML across **three coupled fundraising workflows**:

1. **Loop 1 — Shelter Triage & Micro-Campaign Bundles (`/`)**: Ranks every shelter's "Invisible Pet Funding Queue" by *Calibrated Long-Stay Risk × Projected Malaysian RM Monthly Care Cost*, letting rescuers group urgent pets into atomic multi-pet micro-campaigns.
2. **Loop 2 — Uplift Studio & Zero-Cost Photo Clinic (`/studio`)**: Combines an exact C++ TreeSHAP waterfall, constrained model-based counterfactual what-if sliders, a CPU ONNX **Photo Clinic** (12 visual diagnostics + **"One-Click Auto-Enhance & Rescore"**), and bilingual **English / Bahasa Melayu** PNG/SVG shareable donation cards.
3. **Loop 3 — Donor Micro-Sponsor & Glow-Up for Charity (`/donate`)**: Replaces vague appeals with itemized Malaysian RM care bills (`RM 25` Deworming, `RM 80` Vaccination, `RM 150` Spay/Neuter, `RM 180` 30-Day Boarding) paired with **Glow-Up for Charity**, where pet parents score their own pet photo for free, create a collectible card, and optionally pledge `RM 5–10` to unlock HD PNG export and sponsor visually matched non-self **Elevated/High-Risk Shelter Twins**. *(Prototype disclosure: the demo SQLite WAL ledger records **simulated pledges** with no live money movement; production PetFinder.my rollout replaces the pledge endpoint with verified **Stripe Malaysia / FPX / DuitNow / Billplz** webhook settlement directly into registered shelter accounts.)*

---

## 2. Data Science & Modeling Rigor (30%)

FurFund Studio couples both official PetFinder.my Kaggle datasets under strict zero-leakage validation (`eval/eval_gate.py`):

- **Age & Shelter-Duration Confounding Guard**: Globally, `Sterilized == Yes` listings show `41.63%` long-stay risk versus `21.40%` for `Sterilized == No` (`mean Age = 22.5m` vs. `6.0m`; unsterilized `0–3m` pets average `15.96%`, while all `0–3m` pets average `18.46%`). Crucially, sterilized listings show higher long-stay rates across **all five age strata**—which may reflect intake age and prior shelter duration (older or longer-sheltered animals being sterilized before listing) rather than a strict reversal. FurFund Studio therefore locks **23 immutable biological/clinical traits** during what-if simulation, prevents naive models from recommending against sterilization, and enforces LightGBM monotonic constraints on **15 modifiable listing-quality levers** (`PhotoAmt: -1`, `pawpularity_score: -1`, `photo_blur_prob: +1`, `medical_info_unknown_count: +1`), while intentionally leaving **`Fee` unconstrained** to allow non-linear fee behavior. Counterfactual sliders provide constrained model-based what-if estimates rather than randomized causal claims.
- **Model #2 — Multi-Task Vision Scorer (`WinKawaks/vit-tiny-patch16-224`, Apache-2.0)**: Trained on `petfinder-pawpularity-score` (`9,912` images) across frozen 5-fold StratifiedKFold (`eval/frozen_pawpularity_folds.csv`) with a **12% stratified inner-validation split** per fold (zero outer peeking). It emits `pawpularity` `[B, 1]`, 12 photo diagnostics `[B, 12]`, and a **`64-d`** L2-normalized embedding `[B, 64]`. At production `B=1` CPU inference (`0.00000000` normal-vs-SwapGuard arm parity diff):
  - **5 Fold-Quantized INT8 ONNX Models (5-fold OOF)**: RMSE **`18.82208`**, MAE **`13.9838`**, R² **`0.16443`**, Pearson `r` **`0.43576`**, 12-diagnostic mean ROC-AUC **`0.87044`**, **SwapGuard PASS** (`r = 0.00453`, `swap_rmse = 23.72443`).
  - **Reference 5-fold PyTorch FP32 OOF**: RMSE **`18.63939`**, Pearson `r` **`0.44338`**, 12-diagnostic mean ROC-AUC **`0.87387`**, **SwapGuard PASS** (`r = 0.00381`)—only `+0.18269` RMSE quantization cost.
  - The shipped **`5.901 MB`** `pawpularity_vision.onnx` is a full-data student trained with the same ViT-Tiny architecture and dynamic `QUInt8` quantization.
- **Model #1 — 87-Feature Monotone Multimodal LightGBM**: Trained on `14,993` pets across `5,595` rescuers using frozen 5-fold `RescuerID` StratifiedGroupKFold (`0` leaked rescuers). Pure-JSON TF-IDF/24-d SVD, frequency maps, Platt calibration, and QWK cutoffs are fit strictly inside training folds (zero unsafe pickle).

![ML Rigor, Calibration, and Full 87-Feature Counterfactual Sweep](assets/ml_oof_lift_calibration_and_monotone.png)

| Evaluation Arm (Frozen 5-Fold `RescuerID` SGKF) | ROC-AUC | PR-AUC | QWK | Brier | ECE | Fail-Closed Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Full 87-Feat Monotone Multimodal** | **0.77077** | **0.55879** | **0.40331** | **0.16349** | **0.00905** | **ALL 5 GATES PASS** |
| **Live Sentiment Surrogate** *(no Google NLP JSON)* | **0.76962** | — | **0.40230** | — | — | Serving parity `-0.00115` AUC |
| **Immutable-Only 23-Feat Baseline** | `0.73352` | `0.50721` | `0.36174` | `0.17344` | `0.00730` | SwapGuard PASS (`0.51111`) |
| **Modifiable Lift (`Full − Immutable`)** | **`+0.03724`** | **`+0.05158`** | **`+0.04156`** | `-0.00995` | — | 95% CI ROC `[+0.02639, +0.04631]` · PR `[+0.03508, +0.06739]` |
| **Gate 2 — Global SwapGuard** *(deranged)* | `0.50668` | — | `0.01535` | — | — | **PASS** (`0.47 <= AUC <= 0.53`, `abs(QWK) <= 0.03`) |
| **Gate 3 — CounterfactualGuard** *(mod swapped)* | `0.66258` | — | — | — | — | **PASS** (`<= 0.73352 + 0.005`) |

---

## 3. Functionality, UX & Security Hygiene (20%)

Built editorial-first (`DESIGN.md`) in warm daylight archival cream (`#FAF7F2`), rescue terracotta (`#C85A32`), and forest trust green (`#1F6F54`), FurFund Studio is responsive down to `390px` mobile screens.

![Shelter Triage Queue](assets/01_shelter_triage.png)

- **Zero-Upload Judge Flow**: Every tab ships preloaded with real PetFinder.my shelter cohorts so judges can inspect Shelter Triage, launch **Uplift Studio** (`assets/02_uplift_photo_studio.png`), click **"One-Click Auto-Enhance & Rescore"**, export EN/BM cards, record a simulated pledge, and match non-self **Shelter Twins** (`assets/03_donate_glowup_twins.png`) without uploading files. `twin_index.npz` (`[5310, 64]`) indexes **`5,310` elevated/high-risk pets (`prob_long_stay >= 30%`, including `2,905` exceeding the `>= 45%` urgent tier)** with `~2.4 ms` median cosine lookup.
- **Serving Parity & Security**: FastAPI mirrors `src/ml/` byte-for-byte on OpenCV/ONNX preprocessing, care costs, and stay days. Startup verifies all 7 artifact SHA256s and 5 manifest gates (`FURFUND_REQUIRE_LIVE_ML=true` fails closed with HTTP `503`). Optional BYOK copy polish enforces a strict **5-provider HTTPS allowlist** (`OpenAI`, `OpenRouter`, `Groq`, `DeepSeek`, `Google Gemini`) blocking SSRF, while `$0` deterministic EN/BM templates work offline. Uploads enforce JPEG/PNG/WEBP checks, `8 MB` / `25MP` bomb limits, path-traversal defense, and a `10 s` deadline. Zero live `petfinder.my` scraping exists.

---

## 4. Operating Cost & Budget Deployment Economics (10%)

To remain viable for Malaysian NGOs—and compete for the separate **`$5,000` Budget Deployment Award**—FurFund Studio runs single-process CPU inference (`FastAPI + ONNX Runtime + LightGBM + SQLite WAL + React SPA`) with **zero GPU servers** and **zero PyTorch runtime**.

![Budget Deployment Bundle, Multi-Tier Latency, and Unit Economics](assets/unit_economics_and_architecture.png)

- **Compact Footprint**: **`12.396 MB`** total release directory (`12.387 MB` across 7 SHA256 payloads + `manifest.json`).
- **Multi-Tier Measured Benchmarks** *(strictly separating offline stages from live HTTP servers)*:
  - *Offline CPU stages (`src/ml/inference.py`, workstation)*: `3.54 ms` p50 Triage+TreeSHAP + `23.22 ms` p50 single-pass ONNX+OpenCV+Twins (`26.77 ms` summed stage p50 / `31.61 ms` summed stage p95; `226.5 MB` RSS; excludes auto-enhance & second pass).
  - *Live Workstation WebApp (`02`/`04`)*: `368.8 ms` dual-pass Photo Clinic with auto-enhance; `391.8 MB` RSS.
  - *Live Cloud VPS Container (`sf-us`, 1.0 vCPU / 1 GiB RAM Docker, `mode=live_ml`)*: **`46.58 ms`** p50 `POST /api/score/pet`, **`~1.26 s`** dual-pass `POST /api/score/photo` with auto-enhance & twins, **`281.8 MB` live RSS**.
- **Per-1,000-Active-User Economics**: A **`$6.00/mo`** 1 GiB DigitalOcean CPU VPS (`RM 26.70/mo` @ `4.45 MYR/USD`, `$0.00/req` inference; optional HF Spaces Docker target) serves **1,000 active users/month** for `$6.00`. Under **Stripe Malaysia domestic card fees (`3% + RM 1.00`)**, each `RM 25` gift nets `RM 23.25`—breaking even at **`2` gifts/month (`RM 46.50 > RM 26.70`)**; under the UI's hypothetical `2.5%` FPX default (`assets/04_ml_rigor_economics.png`), each `RM 25` gift nets `RM 24.38` (also `2` gifts/mo), so `40` monthly donors net `RM 930–975/mo`. By contrast, an illustrative cloud LLM wrapper (`1,000` users × `5` vision+copy calls/mo = `5,000` calls @ `$0.036/call`) costs **`$180/mo` (`RM 801/mo`)**—a **96.7% cost reduction**—and an illustrative `$75/mo` T4 GPU VM assumption costs `RM 333.75/mo`.

---

## 5. Writeup, Demo Video & Reproducibility (10%)

Our public Kaggle Notebook cleanly separates two paths: (1) a **standalone competition-only fast run (`MODE="fast_repro"`)** requiring only Kaggle inputs, which trains a CPU diagnostic-table Pawpularity baseline (`RMSE ~20.60`) and `21/50`-feature tabular+TF-IDF/SVD (`16` SVD dims, `9` constraints, no ViT-Tiny or Google NLP JSONs) LightGBMs (`ROC-AUC ~0.74`) through strict fail-closed gates; and (2) **full 23/87-feature multimodal release replay & GPU training**, which requires the repository's `src/ml/`, `eval/frozen_*.csv`, `artifacts/release/`, and `.local/ml_work/` OOF parquets, backed by automated tests (`tests/`) and a two-step Nginx/Certbot VPS guide (`deploy/VPS_DEPLOY.md`). Third-party components use permissive licenses—`WinKawaks/vit-tiny-patch16-224` (`Apache-2.0`), Pillow (`MIT-CMU`), ONNX Runtime/LightGBM/FastAPI/React/Tailwind (`MIT`), NumPy/SciPy/scikit-learn/OpenCV (`BSD`/`Apache-2.0`)—with project code intended for open-source `MIT` release (`LICENSE` on `main`), separate from Kaggle dataset terms.

# FurFund Studio — Zero-GPU Multimodal ML Fundraising Workbench for PetFinder.my Shelters

[![License: MIT](https://img.shields.io/badge/License-MIT-1F6F54.svg)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-petfinder.medai--zjgsu.cn-C85A32.svg)](https://petfinder.medai-zjgsu.cn)
[![Kaggle Notebook](https://img.shields.io/badge/Kaggle-Public%20Notebook-20BEFF.svg)](https://www.kaggle.com/code/birdinfuture/furfund-studio-petfinder-ai-fur-good)

![FurFund Studio Cover](submission/assets/cover_image_16x9.png)

> **Kaggle Competition**: `petfinder-ai-fur-good` (*PetFinder.my — AI Fur Good*, Main Track + Budget Deployment Award)
> **Live WebApp**: [https://petfinder.medai-zjgsu.cn](https://petfinder.medai-zjgsu.cn)
> **Public Kaggle Notebook**: [https://www.kaggle.com/code/birdinfuture/furfund-studio-petfinder-ai-fur-good](https://www.kaggle.com/code/birdinfuture/furfund-studio-petfinder-ai-fur-good)
> **Demo Video (`<= 3` min)**: [https://petfinder.medai-zjgsu.cn/demo/furfund_studio_demo.mp4](https://petfinder.medai-zjgsu.cn/demo/furfund_studio_demo.mp4)

---

## Overview

**FurFund Studio** is a production-hardened, zero-GPU multimodal ML fundraising workbench built for Malaysian animal shelters and rescuers on PetFinder.my. Grounded in both official Kaggle datasets (`14,993` shelter listings across `5,595` rescuers in `petfinder-adoption-prediction` and `9,912` scored images in `petfinder-pawpularity-score`), it operationalizes calibrated ML across three coupled workflows:

1. **Loop 1 — Shelter Triage & Micro-Campaign Bundles (`/`)**: Ranks every shelter's "Invisible Pet Funding Queue" by *Calibrated Long-Stay Risk × Monthly Malaysian RM Care Cost*, with one-click zero-upload judge exploration and atomic multi-pet campaign bundling.
2. **Loop 2 — Uplift Studio & CPU ONNX Photo Clinic (`/studio`)**: Combines exact C++ TreeSHAP attribution, 23 locked immutable traits (guarding against Age & Shelter-Duration confounding), 15 monotone listing-quality levers, a `5.901 MB` INT8 ONNX ViT-Tiny Photo Clinic (12 photo diagnostics + *"One-Click Auto-Enhance & Rescore"*), and bilingual **English / Bahasa Melayu** PNG/SVG shareable donation cards (plus optional 5-provider HTTPS-allowlisted BYOK copy polish).
3. **Loop 3 — Donor Micro-Sponsor & Glow-Up for Charity (`/donate`)**: Replaces vague asks with itemized Malaysian RM care bills (`RM 25–180`, simulated SQLite WAL demo pledges with a Stripe Malaysia / FPX / DuitNow / Billplz production webhook path) and **Glow-Up for Charity**, matching user pet photos via a `64-d` cosine index (`5,310` elevated/high-risk shelter animals) to 3 non-self **Shelter Twins**.
4. **Live Telemetry & `$6/mo` Unit Economics (`/economics`)**: Surfaces real process telemetry, an interactive unit-economics calculator, and live verification badges across all 5 fail-closed ML gates.

---

## Verified ML Rigor (`furfund-ml-v1.1`, All 5 Fail-Closed Gates `PASS`)

All validation splits are frozen (`eval/frozen_rescuer_folds.csv`, `eval/frozen_pawpularity_folds.csv`) and audited by `eval/eval_gate.py`:

| Evaluation Arm | Split & Protocol | Verified OOF Metrics | Anti-Shortcut Gate |
| :--- | :--- | :--- | :--- |
| **Model #2: ViT-Tiny (`Apache-2.0`, 5-Fold INT8 ONNX)** | Frozen 5-fold Pawpularity SKF (`9,912` images, 12% inner-val selection, `B=1` parity `0.00000000`) | **RMSE `18.82208`**, MAE `13.9838`, R² `0.16443`, `r = 0.43576`, 12-diag mean AUC **`0.87044`** *(FP32 ref: RMSE `18.63939`, diag AUC `0.87387`)* | SwapGuard **PASS** (`r = 0.00453`) |
| **Model #1: 87-Feat Monotone Multimodal LightGBM** | Frozen 5-fold `RescuerID` SGKF (`14,993` pets, `5,595` rescuers, `0` leaked rescuers) | **ROC-AUC `0.77077`**, PR-AUC **`0.55879`**, QWK **`0.40331`**, Brier **`0.16349`**, ECE **`0.00905`** | SwapGuard **PASS** (`0.50668`, `abs(QWK)=0.01535`) |
| **Immutable-Only 23-Feat Baseline** | Same frozen 5-fold `RescuerID` SGKF | ROC-AUC `0.73352`, PR-AUC `0.50721`, QWK `0.36174`, Brier `0.17344`, ECE `0.00730` | SwapGuard **PASS** (`0.51111`) |
| **Modifiable Listing Lift (`Full − Immutable`)** | `RescuerID`-clustered paired bootstrap | **`+0.03724` ROC-AUC** (95% CI `[+0.02639, +0.04631]`), **`+0.05158` PR-AUC**, **`+0.04156` QWK** | CounterfactualGuard **PASS** (`0.66258`) |
| **Live Sentiment Surrogate Parity** | Same frozen 5-fold `RescuerID` SGKF (no Google NLP JSON at serving) | ROC-AUC **`0.76962`**, QWK **`0.40230`** | `-0.00115` AUC delta |

### Multi-Tier CPU Footprint & Budget Economics
- **Total Release Bundle**: **`12.396 MB`** (`12.387 MB` across 7 SHA256-verified payloads + `manifest.json`; zero PyTorch runtime).
- **Offline CPU Stages (`src/ml/inference.py`, workstation)**: `3.54 ms` Triage+TreeSHAP p50 + `23.22 ms` 1-pass ONNX+OpenCV+Twins p50 (`26.77 ms` summed stage p50 / `31.61 ms` p95; `226.5 MB` RSS).
- **Live Cloud VPS (`1.0 vCPU / 1 GiB RAM` Docker at `https://petfinder.medai-zjgsu.cn`)**: **`46.58 ms`** p50 `POST /api/score/pet`, **`~1.26 s`** dual-pass `POST /api/score/photo` with auto-enhance & twins, **`281.8 MB` live RSS**.
- **Per-1,000-Active-User Economics**: `$6.00/mo` (`RM 26.70/mo` @ `4.45 MYR/USD`, `$0.00/req` inference) breaks even at **2 `RM 25` gifts/month** under both Stripe Malaysia domestic card fees (`3% + RM 1.00` -> `RM 23.25` net) and a hypothetical `2.5%` FPX rate (`RM 24.38` net).

---

## Repository Layout

```text
├── src/ml/                 # Dual-dataset training, INT8 ONNX export, monotone LightGBM, CPU inference
├── eval/                   # Protected fail-closed eval_gate.py + frozen 5-fold CSVs (RescuerID & Pawpularity)
├── webapp/
│   ├── backend/            # Hardened single-process FastAPI + ONNX Runtime + LightGBM + SQLite WAL
│   └── frontend/           # Editorial React + Vite + Tailwind SPA (4 pages, responsive 390px-1440px)
├── deploy/                 # Multi-stage Dockerfile, docker-compose.yml, Nginx + Certbot VPS deploy pack
├── submission/             # Kaggle Notebook (+ builder), <=1,500w Writeup, Demo Script, Charts & Screenshots
├── experiments/            # Append-only structured experiment JSON ledgers (tools/record.py)
├── tests/                  # Automated tests for eval gates, ML pipeline, WebApp API/security, & submission pack
└── LICENSE                 # MIT License (project code; third-party datasets/weights retain their own terms)
```

---

## Quickstart

### 1. Run Tests & Gate Verification
```bash
python -m unittest discover -s tests -p "test_*.py" -v
python tools/record.py check
```

### 2. Retrain Full Multimodal Pipeline & Export `12.396 MB` Release Bundle
Requires the official competition datasets at `PETFINDER_DATA_DIR`:
```bash
export PETFINDER_DATA_DIR=/path/to/petfinder-ai-fur-good
python src/ml/prep_vision_cache.py
python src/ml/train_pawpularity.py
python src/ml/export_vision_and_extract.py
python src/ml/train_triage.py
python src/ml/benchmark_release.py
```

### 3. Deploy Single-Process CPU Stack (Docker + Nginx + Let's Encrypt)
See [`deploy/VPS_DEPLOY.md`](deploy/VPS_DEPLOY.md) for the full 2-step HTTP -> Certbot HTTPS deployment runbook:
```bash
cd webapp/frontend && npm ci && npm run build
cd ../../deploy && docker compose up -d --build
```

---

## License & Compliance
- **Project Code**: Released under the [MIT License](LICENSE) for open-source shelter adoption.
- **Third-Party Components**: `WinKawaks/vit-tiny-patch16-224` (`Apache-2.0`), Pillow (`MIT-CMU`), ONNX Runtime / LightGBM / FastAPI / React / Tailwind (`MIT`), NumPy / SciPy / scikit-learn / OpenCV (`BSD` / `Apache-2.0`). Competition datasets remain governed by Kaggle's PetFinder.my competition terms.
- **Compliance**: Zero live scraping of `petfinder.my`; demo pledges are clearly disclosed as simulated SQLite WAL entries with no live money movement.

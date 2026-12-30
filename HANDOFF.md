# PetFinder.my AI Fur Good — Kickoff & Handoff Guide (`D:\kaggle-petfinder-ai-fur-good`)

> **Purpose**: Starting checkpoint for the standalone Coordinator conversation in `D:\kaggle-petfinder-ai-fur-good` (`main`). Read this file together with `AGENTS.md` and `REVIEW_CHECKLIST.md`.

---

## 1. Competition Quick Facts (`birdinfuture`)
- **Slug**: `petfinder-ai-fur-good` (*PetFinder.my - AI Fur Good*)
- **Prize / Deadline**: `$50,000` (Main Track + Category Awards) | `2027-02-28 23:59:59 UTC` (~2 months)
- **Competition Type**: **Research Hackathon** — build a working, low-cost, ML-powered online fundraising product/app/tool for animal shelters, rescuers, and PetFinder.my.
- **Required Deliverables (All 4 must stay live through judging)**:
  1. **Live Working Product URL** (judges actively test it)
  2. **Public Reproducible Kaggle Notebook** (EDA + ML training/evaluation)
  3. **Kaggle Writeup (`<= 1,500` words)** (architecture, fundraising impact, cost-benefit analysis)
  4. **Demo Video (`<= 3` min)** + screenshots + cover image
- **Provided Dataset**: `petfinder-adoption-prediction` (tabular + pet descriptions + shelter photos) -> store read-only under `D:\kaggle-data\petfinder-ai-fur-good`.

---

## 2. Locked Stage-1 Decisions & Roadmap (Coordinator in `main`)

1. **Dataset Ready (`birdinfuture`, Rules Accepted)**:
   - Both `petfinder-adoption-prediction` (14,993 train pets, 5,595 unique `RescuerID`, 28.0% `AdoptionSpeed == 4`, 58,311 train images) and `petfinder-pawpularity-score` (9,912 train images with ground-truth `Pawpularity` + 12 photo-quality labels) are extracted read-only under `D:\kaggle-data\petfinder-ai-fur-good`.
2. **Stage-1 Frozen Benchmarks & Specs (`main`)**:
   - Frozen 5-fold splits: `eval/frozen_rescuer_folds.csv` (SHA256 `9b3038c6c9d4ab33`, 0 leaked `RescuerID`s) and `eval/frozen_pawpularity_folds.csv` (SHA256 `912c799e76332b2f`).
   - Fail-closed 3-gate evaluator: `eval/eval_gate.py` (Gate 1 Integrity & Group Leakage, Gate 2 Global Derangement SwapGuard, Gate 3 Modifiable-Feature CounterfactualGuard).
   - Product & integration specs locked: `DESIGN.md` (**FurFund Studio** targeting Main Track + Budget Deployment $5k, VPS-first Docker + Nginx/Let's Encrypt deployment) and `MODEL_CONTRACT.md`.
   - Key Stage-1 EDA insights: `PhotoAmt` drops long-stay risk 3.6x (`62.5%` at 0 photos -> `17.4%` at 7+ photos); Mixed-Breed dogs (`34.3%`), adolescent/adult 7m–3y pets (`42.6–42.8%`), injured pets (`35.6–41.2%`), multi-pet litters (`33.6–37.3%`), and outer states (`33.6–42.7%`) face the steepest funding gap; **Age–Sterilization Simpson's Paradox** identified and guarded via strict Immutable vs. Modifiable feature separation.
3. **Stage 2 — Completed & Merged on `main` (`SHIP · 0 P0 / 0 P1`, Tag `mvp-furfund-v1`)**:
   - **`pf-ml-models` (`72cdf26` merged)**:
     - Dual-dataset zero-leakage pipeline exported to `D:\kaggle-petfinder-ai-fur-good\artifacts\release\` (**`12.396 MB`** total, all 7 file SHA256s in `manifest.json`; OOF replay parquets preserved in `.local/ml_work/`).
     - **Model #2 (ViT-Tiny Apache-2.0 -> `5.90 MB` INT8 ONNX, 12% inner-val selection, `B=1` 0.00000000 SwapGuard parity)**: 5-fold ONNX OOF RMSE **`18.82208`**, `r = 0.43576`, 12-diagnostic mean ROC-AUC **`0.87044`** (`SwapGuard PASS r = 0.00453`; PyTorch FP32 OOF RMSE `18.63939`, diag AUC `0.87387`).
     - **Model #1 (Monotone Multimodal LightGBM, 5-fold `RescuerID` StratifiedGroupKFold, 0 leaked rescuers)**: ROC-AUC **`0.77077`**, PR-AUC **`0.55879`**, QWK **`0.40331`**, Brier **`0.16349`**, ECE **`0.00905`**; modifiable lift **`+0.03724`** over immutable baseline `0.73352` (cluster 95% CI `[0.02639, 0.04631]`, live sentiment surrogate OOF ROC-AUC `0.76962`, `SwapGuard PASS 0.50668`, `CounterfactualGuard PASS 0.66258`).
     - Zero-PyTorch CPU benchmark: p50 **`26.77 ms`**, p95 **`31.61 ms`**, RSS **`226.5 MB`**.
   - **`pf-webapp` (`55d6816` merged)**:
     - Single-process FastAPI + ONNX/LightGBM + SQLite WAL backend + warm editorial 4-page React/Vite/Tailwind SPA (`78.70 kB` gzip) implementing all 3 FurFund Studio loops, strict 5-provider BYOK HTTPS allowlist (no SSRF), fail-closed 7-file SHA256 + 5-gate verification (`FURFUND_REQUIRE_LIVE_ML=true` -> HTTP 503 on broken release), byte-for-byte OpenCV/ONNX/care-cost/stay-day parity, monotone isolated counterfactual sliders, signed SVG/PNG EN/BM cards, atomic multi-pet bundle splits, non-self Shelter Twins, JPEG/PNG/WEBP + 25MP bomb + 10s deadline guards, and VPS Docker + 2-step Nginx/Certbot deploy pack (`deploy/VPS_DEPLOY.md`).
   - **Independent Red-Team Audit**: Initial Codex (`gpt-6.3-astra`) BLOCK (7 P0 + 7 P1) + partial browser catch (4 edge cases) -> all fixed -> independent re-audit & delta sign-off **`SHIP (0 P0, 0 P1)`**.
4. **Stage 3 — VPS Container Live & Submission Pack Merged (`SHIP · 0 P0 / 0 P1`, Tag `submission-pack-v1`)**:
   - **Live VPS Container (`sf-us`, `47.251.127.126`, 1.0 vCPU / 1 GiB RAM Docker)**:
     - `furfund-studio` is **`Up (healthy)`** on `127.0.0.1:8000` with all 7 SHA256-verified ML artifacts (`12.396 MB`), label CSVs, and **1,949** prioritized original shelter photos (`mode=live_ml`, `all_gates_pass=true`, `require_live_ml=true`, `catalog_count=14993`, `sqlite_wal=true`).
     - Real live VPS telemetry: `POST /api/score/pet` p50 **`46.58 ms`**, `POST /api/score/photo` (`auto_enhance=true` dual ONNX pass + non-self Shelter Twins) **`~1.26 s`** (well under 10s SLA), live container RSS **`281.8 MB`**.
     - Pending only user's target subdomain DNS `A -> 47.251.127.126` to complete 2-step Nginx + Certbot Webroot HTTPS (`/etc/nginx/conf.d/`) and tag `demo-live-v1`.
   - **Submission Pack (`submission/`, merged `7c30af4` with Codex + independent delta sign-off `SHIP · 0 P0 / 0 P1`) + Root MIT `LICENSE` (`3180bb6`)**:
     - Public Reproducible Kaggle Notebook: `submission/furfund_studio_kaggle_notebook.ipynb` (+ `submission/build_notebook.py`) — verified standalone on an isolated clean-Kaggle-kernel run (zero repo files, strict fail-closed inline gates matching `eval/eval_gate.py`) AND full 23/87-feature release replay/training mode.
     - Kaggle Writeup: `submission/KAGGLE_WRITEUP.md` (`1,463` raw words <= 1,500 cap, 100% metric consistency, per-1,000-active-user economics, simulated pledge disclosure & payment path, 3-tier benchmark honesty).
     - Demo Video Script: `submission/DEMO_VIDEO_SCRIPT.md` (`228` spoken words, `~2:25` runtime <= 3:00 cap).
     - Visual Assets (`submission/assets/`): 3 publication Matplotlib figures, 4 real `live_ml` `1440×900` WebApp screenshots, and `1600×900` cover image.
   - **Remaining Pre-Submission Steps (`final-submission-v1`)**:
     1. Bind user's public HTTPS subdomain on `sf-us` via Nginx + Certbot -> tag `demo-live-v1`.
     2. Push Kaggle Notebook under `birdinfuture` & record the `2:25` demo video from `submission/DEMO_VIDEO_SCRIPT.md`.
     3. Replace the 4 URL placeholders (`[LIVE_DEMO_URL]`, `[KAGGLE_NOTEBOOK_URL]`, `[DEMO_VIDEO_URL]`, `[GITHUB_REPO_URL]`) in `submission/KAGGLE_WRITEUP.md` -> tag `final-submission-v1`.

---

## 3. Recommended GitHub Remote Setup

```powershell
# Start Private during active development; open-source cleanly upon submission/winning per rules
git -C D:\kaggle-petfinder-ai-fur-good remote add origin https://github.com/<your-username>/kaggle-petfinder-ai-fur-good.git
git -C D:\kaggle-petfinder-ai-fur-good push -u origin main
git -C D:\kaggle-petfinder-ai-fur-good push origin --tags
```

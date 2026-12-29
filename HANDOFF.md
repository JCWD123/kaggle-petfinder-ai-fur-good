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
3. **Stage 2 — Parallel Orca Child Worktrees (`--no-parent` / `new-top-level`)**:
   - **`pf-ml-models`**: Dual-dataset ML pipeline (`pawpularity_vision.onnx` `<10 MB` + `RescuerID` 5-Fold LightGBM + exact TreeSHAP counterfactual engine + precomputed `shelter_catalog.parquet` + `twin_index.npz`), verified by `eval/eval_gate.py` and logged in `experiments/*.json`.
   - **`pf-webapp`**: FurFund Studio (`FastAPI + ONNX/LightGBM + SQLite WAL + React/Vite/Tailwind` per `DESIGN.md` & `MODEL_CONTRACT.md`), Docker + Nginx/Let's Encrypt VPS deployment pack, `pytest` contract tests + headless browser E2E smoke checks.
   - **Red-Team Reviewer & `pf-submission`**: Audit against `REVIEW_CHECKLIST.md` (`SHIP`), then public reproducible Kaggle Notebook + `<= 1,500`-word Writeup + `<= 3`-min Demo Video.
4. **Stage 3 — Milestone Snapshots**:
   - Tag key releases (`mvp-ml-v1`, `demo-live-v1`, `final-submission-v1`) and link GitHub PRs via `orca reference add`.

---

## 3. Recommended GitHub Remote Setup

```powershell
# Start Private during active development; open-source cleanly upon submission/winning per rules
git -C D:\kaggle-petfinder-ai-fur-good remote add origin https://github.com/<your-username>/kaggle-petfinder-ai-fur-good.git
git -C D:\kaggle-petfinder-ai-fur-good push -u origin main
git -C D:\kaggle-petfinder-ai-fur-good push origin --tags
```

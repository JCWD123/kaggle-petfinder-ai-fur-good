# AGENTS — PetFinder.my: AI Fur Good Hackathon (`D:\kaggle-petfinder-ai-fur-good`)

## Mandatory Session Startup (Read First!)
- Read **`HANDOFF.md`** and **`APP_ARCHITECTURE_GUIDE.md`** before designing features, training models, or building the web app.
- Global workstation conventions (Python runtimes, Kaggle API, Orca worktree/PR/Tag hygiene) live in `C:\Users\HP\.agents\skills\aegis-ml-research\SKILL.md`.

## Competition Context & Judging Rubric
- **Competition**: Kaggle `petfinder-ai-fur-good` (*PetFinder.my - AI Fur Good*, `$50,000`, deadline `2027-02-28 23:59:59 UTC`).
- **Format**: **Hackathon Application + ML Competition** (panel-judged, NOT an automated CSV leaderboard).
- **Kaggle account**: Submit strictly under **`birdinfuture`** (`C:\Users\HP\.kaggle\access_token`). Respect Kaggle's one-account and no-private-sharing-outside-teams rules.
- **Shared read-only data directory**: `D:\kaggle-data\petfinder-ai-fur-good` (never copy images/CSVs into child worktrees).
- **Four Judging Pillars**:
  1. **Impact & Utility**: Directly increases online fundraising conversion, shelter visibility, and urgent/high-risk animal funding for PetFinder.my, shelters, and rescuers.
  2. **Data Science / ML Integration**: Grounded in real, reproducible ML trained on the provided `petfinder-adoption-prediction` dataset (tabular + text + images) — NOT a thin LLM prompt wrapper!
  3. **Technical Feasibility & Cost Efficiency**: Explicitly optimize hosting, API, and inference cost vs. expected funds raised. Prefer lightweight distilled/quantized/CPU-friendly or client-side models with transparent unit-economics math.
  4. **User Experience & Live Execution**: Polished, continuously available live web demo URL + public reproducible Kaggle Notebook + `<= 1,500`-word Writeup + `<= 3`-min Demo Video.

## Strict Competition Rules & Engineering Hygiene
- **NO Live Scraping**: NEVER scrape or query the live `petfinder.my` website or mobile app outside permitted competition parameters.
- **Open-Source Readiness**: Keep all dependencies, code, and model licenses clean and open-source compatible (winning solutions are required to be open-sourced for shelter benefit).
- **Anti-Shortcut & Evaluation Integrity**:
  - For every ML component (e.g., high-risk long-stay triage / adoption-speed risk predictor / photo-quality & fundraising appeal scorer), validate on a frozen GroupKFold split (grouped by `RescuerID` to prevent rescuer leakage!) and pass `SwapGuard` via `eval/eval_gate.py`.
  - Run heavy local training through `tools/gpuq.py run --gpu/--cpu ...` (`D:\minianaconda\envs\nanogpt\python.exe` for PyTorch/GPU, `D:\minianaconda\python.exe` for CPU/GBDT).
  - Record numeric ML experiments in `experiments/*.json` via `tools/record.py add ...`.
  - Keep parallel Orca worktrees cleanly split by ownership (e.g. `pf-ml-models`, `pf-webapp`, `pf-writeup`) with `--no-parent`, and audit against `REVIEW_CHECKLIST.md` before merging to `main`.

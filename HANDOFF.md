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

## 2. Immediate First-Session Roadmap (Coordinator in `main`)

1. **Accept Rules & Download Dataset** (under `birdinfuture` at `https://www.kaggle.com/competitions/petfinder-ai-fur-good/rules`):
   ```powershell
   D:\minianaconda\python.exe -m kaggle competitions download -c petfinder-ai-fur-good -p D:\kaggle-data\petfinder-ai-fur-good
   Expand-Archive -Path D:\kaggle-data\petfinder-ai-fur-good\petfinder-ai-fur-good.zip -DestinationPath D:\kaggle-data\petfinder-ai-fur-good -Force
   ```
2. **Stage 1 — Data-Driven Problem Discovery & Product Architecture (`main`)**:
   - Run fast EDA on `petfinder-adoption-prediction` (`train.csv`, images, `RescuerID`, `AdoptionSpeed`, `Fee`, `PhotoAmt`, `Description`, `Health`, `Age`, `Breed`) to quantify **which exact shelter animals are chronically under-funded / high-risk for slow adoption** and **what modifiable listing factors (photo lighting/framing, medical/story copy clarity, urgency framing, campaign bundling) measurably move outcomes**.
   - Lock a crisp, high-impact product concept + unit-economics cost model (targeting near-$0/month shelter operating cost via CPU-quantized/ONNX or free-tier hosting).
3. **Stage 2 — Parallel Orca Child Worktrees (`--no-parent`)**:
   - **`pf-ml-models`**: Frozen `RescuerID`-grouped CV + `SwapGuard` (`eval/eval_gate.py`); train lightweight multimodal models (e.g., LightGBM + compact vision/photo-quality scorer + text explainability / donor-urgency triage) exported to ONNX/lightweight format.
   - **`pf-webapp`**: Build and deploy the polished, live interactive fundraising studio / shelter triage dashboard with real model inference + shareable donor campaign cards + live ROI simulator.
   - **`pf-submission`**: Public reproducible Kaggle Notebook + `<= 1,500`-word Writeup + demo script/screenshots.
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

# FurFund Studio — Demo Video Storyboard & Narration Script (`2:45` Total)

> **Target Runtime**: `2:45` (strictly `<= 3:00` Kaggle Hackathon cap)
> **Resolution**: `1920×1080` (or `1440×900` crisp browser recording), warm daylight browser chrome, live `mode=live_ml` FurFund Studio instance.
> **Demo Flow Guarantee**: Showcases the **3-click zero-upload judge flow** first, followed by a real live photo upload, verified CPU latency, and unit-economics audit.

---

## Production Checklist Before Recording
- Confirm `GET /health` returns HTTP `200`, `mode: "live_ml"`, `all_gates_pass: true`, `catalog_count: 14993`.
- Keep one clean sample pet JPEG (`< 2 MB`) ready on desktop for Scene 4 live upload.
- Clear browser cache / zoom to `100%` so typography and editorial cards match `submission/assets/01..04_*.png`.

---

## Scene-by-Scene Storyboard & Spoken Script

### Scene 1 — Hook & The Invisible Pet Funding Gap (`0:00 – 0:25` · 25s)
- **Visual**: Open on `submission/assets/cover_image_16x9.png` (5s), then cut to `eda_invisible_pets_and_simpsons_paradox.png` highlighting `62.46% -> 17.43%` (3.6× photo drop) and high-risk cohorts.
- **On-Screen Callouts**:
  - `14,993 PetFinder.my Pets · 5,595 Rescuers · 27.99% Long-Stay (100+ days)`
  - `0 Photos: 62.46% Risk -> 7+ Photos: 17.43% (3.6× Drop)`
- **Narration (~58 words)**:
  > "On PetFinder.my, nearly 28% of shelter pets wait over 100 days for adoption—and adult, injured, and mixed-breed animals stay invisible while consuming the highest veterinary budgets. Yet adding clear photos drops long-stay risk 3.6-fold, from 62.5% to 17.4%. We built **FurFund Studio**: a zero-GPU, multimodal ML fundraising workbench that turns overlooked shelter profiles into high-converting micro-campaigns."

---

### Scene 2 — Click 1: Shelter Triage & Micro-Campaign Bundling (`0:25 – 0:55` · 30s)
- **Visual**: Live browser at `/` (**Shelter Triage** — matches `assets/01_shelter_triage.png`).
- **Exact Click Path**:
  1. Show the live navbar badge (`Live CPU ML · 12.4 MB · $0 GPU`).
  2. Filter by Rescuer or High Risk (`>= 45%`), point at the **Invisible Pet Funding Queue** ranked by *Calibrated Long-Stay Risk × Monthly RM Care Cost*.
  3. Select 2 urgent pets and briefly open **Bundle Micro-Campaign** to show atomic RM funding targets, then **Click 1**: click **"Open in Uplift Studio"** on a top high-risk shelter pet.
- **On-Screen Callouts**:
  - `Loop 1: Invisible Pet Funding Queue`
  - `Ranked by Calibrated P(100+ Days) × Projected RM Monthly Care`
- **Narration (~72 words)**:
  > "Everything works in three clicks with zero uploads required. On **Shelter Triage**, rescuers see all 14,993 real PetFinder.my pets scored strictly out-of-fold by our 87-feature LightGBM model and ranked by long-stay risk times projected Malaysian Ringgit care cost. Rescuers can bundle urgent pets into one micro-campaign, or—Click One—jump straight into the **Uplift & Photo Studio** for any overlooked animal."

---

### Scene 3 — Click 2: TreeSHAP, Monotone Counterfactuals & Live Photo Clinic (`0:55 – 1:40` · 45s)
- **Visual**: Live browser at `/studio` (**Uplift & Photo Studio** — matches `assets/02_uplift_photo_studio.png`).
- **Exact Click Path**:
  1. Point to the **Exact C++ TreeSHAP Risk Waterfall** showing *Immutable Traits* (locked due to Age–Sterilization Simpson's Paradox) vs. *Modifiable Listing Factors*.
  2. **Click 2**: Click **"Analyze & Auto-Enhance"** in the center **Live Photo Clinic** — show real-time `5.901 MB` INT8 ONNX ViT-Tiny Pawpularity score, 12 diagnostic probabilities (`Blur`, `Occlusion`, `Eyes`, `Face`, `Near`), and before/after enhanced photo rescore in ~23 ms on CPU.
  3. Drag the **PhotoAmt** slider up to `6` and toggle medical clarity — show the strictly monotone risk drop (zero paradox inversions) and click **EN / BM** toggle to preview and export a bilingual shareable PNG/SVG donation card (noting optional 5-provider allowlisted BYOK polish, `$0` default).
- **On-Screen Callouts**:
  - `Loop 2: Exact TreeSHAP + 15 Monotone Constraints (23 Immutable Traits Locked)`
  - `5.901 MB INT8 ONNX Photo Clinic · 12-Diag AUC 0.87044 · EN / BM Share Cards`
- **Narration (~108 words)**:
  > "Inside the **Uplift Studio**, exact TreeSHAP explains *why* this pet is at risk—while locking all 23 immutable biological and clinical traits to prevent the Age–Sterilization Simpson's Paradox. Click Two runs our 5.9-megabyte INT8 ONNX **Photo Clinic** locally on CPU, scoring visual appeal and 12 photo diagnostics in 23 milliseconds, auto-enhancing exposure and framing, and rescoring before-and-after uplift. As we raise photo count and clarify medical status, our monotone LightGBM sliders show strictly consistent risk reduction—then export a bilingual English and Bahasa Melayu donation card with zero paid LLM API calls."

---

### Scene 4 — Click 3 + Live Upload: Itemized Sponsoring & Glow-Up Shelter Twins (`1:40 – 2:15` · 35s)
- **Visual**: Live browser at `/donate` (**Donor Micro-Sponsor & Glow-Up** — matches `assets/03_donate_glowup_twins.png`).
- **Exact Click Path**:
  1. On **Sponsor an Invisible Pet**, click **"Fund RM 25"** (Deworming) -> show instant SQLite WAL persistence and the generated **Transparent Impact Receipt**.
  2. **Click 3**: Switch to **Glow-Up for Charity**, click one instant preloaded sample (or upload the local pet JPEG) -> show instant ONNX Pawpularity score, stylized collectible card, optional `RM 5–10` pay-what-you-want unlock, and **3 visually matched, non-self High-Risk Shelter Twins** retrieved via 128-d cosine similarity from `twin_index.npz`.
- **On-Screen Callouts**:
  - `Loop 3: Itemized RM 25/80/150/180 Care Bills + SQLite WAL Receipts`
  - `Glow-Up for Charity -> 128-d Cosine Match to Non-Self High-Risk Shelter Twins`
- **Narration (~82 words)**:
  > "On the donor side, we replace vague giving with itemized Malaysian Ringgit vet bills—like RM 25 for deworming or RM 80 for vaccination—persisted in SQLite WAL with instant impact receipts. To drive organic viral growth, Click Three opens **Glow-Up for Charity**: pet parents upload their own pet's photo for a free ONNX Pawpularity card, unlock an HD download with a RM 5–10 micro-gift, and get matched with three visually similar high-risk **Shelter Twins** to sponsor."

---

### Scene 5 — ML Rigor, Fail-Closed Gates & $6/mo Budget Economics (`2:15 – 2:45` · 30s)
- **Visual**: Live browser at `/economics` (**ML Rigor & Unit Economics** — matches `assets/04_ml_rigor_economics.png`), briefly flashing `unit_economics_and_architecture.png` for the final 6s CTA.
- **Exact Click Path**:
  1. Highlight the 5 green **PASS** fail-closed badges (`RescuerID Zero Leakage`, `SwapGuard`, `CounterfactualGuard`, `Pawpularity SwapGuard`, `All Gates PASS`) and exact CV metrics (`0.77077` ROC-AUC, `+0.03724` modifiable lift, `0.00905` ECE, `18.82208` INT8 ONNX RMSE).
  2. Highlight measured live CPU latency (`26.77 ms` p50, `31.61 ms` p95, `226.5 MB` RSS, `12.396 MB` bundle) and the **`$6/mo` CPU VPS** break-even card (`RM 26.70/mo`, `$0.00/req`, break-even = **`2` net `RM 25` gifts/month** vs. `~$180/mo` LLM wrapper).
- **On-Screen Callouts**:
  - `0.77077 OOF ROC-AUC (+0.03724 Lift) · ECE 0.00905 · All 5 Gates PASS`
  - `12.396 MB Bundle · 26.77 ms CPU p50 · $6/mo VPS -> 2-Gift Break-Even`
- **Narration (~75 words)**:
  > "Finally, our audit page proves every claim live. Validated on frozen 5-fold RescuerID CV with zero leakage, our pipeline achieves `0.77077` ROC-AUC, `+0.03724` modifiable lift, `0.00905` calibration error, and passes every SwapGuard and CounterfactualGuard gate. With a `12.4`-megabyte zero-PyTorch bundle running at `26.8` milliseconds on a `$6`/month CPU VPS, FurFund Studio breaks even after just **two RM 25 donations a month**—100% open-source and ready for Malaysian shelters today."

---

**Total Spoken Word Count**: ~395 words (~145 wpm natural pace -> **2 minutes 43 seconds**).

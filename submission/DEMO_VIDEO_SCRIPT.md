# FurFund Studio — Demo Video Storyboard & Narration Script (`2:25` Target, Hard Cap `<= 3:00`)

> **Target Runtime**: **`2:25`** (strictly `<= 3:00`; **228 raw spoken words** / ~290 expanded spoken words ≈ **2:05–2:20** at 145 wpm with natural UI pauses)
> **Resolution**: `1920×1080` (or `1440×900` crisp daylight capture), live `mode=live_ml` FurFund Studio instance.
> **Demo Guarantee**: Showcases the **zero-upload judge flow** across preloaded real shelter cohorts plus a live photo upload, honest multi-tier CPU latency, and simulated-pledge disclosure.

---

## Production Checklist Before Recording
- Confirm `GET /health` returns HTTP `200`, `mode: "live_ml"`, `all_gates_pass: true`, `catalog_count: 14993`.
- Keep one sample pet JPEG (`< 2 MB`) ready on desktop for Scene 4 live upload.
- Browser zoom at `100%` matching `submission/assets/01..04_*.png`.

---

## Scene-by-Scene Storyboard & Spoken Script

### Scene 1 — Hook & Observational Funding Gap (`0:00 – 0:22` · 22s)
- **Visual**: Open on `cover_image_16x9.png` (4s), then cut to `eda_invisible_pets_and_simpsons_paradox.png` highlighting `62.46%` vs `17.43%` (3.6× observational gap).
- **On-Screen Callouts**: `14,993 Pets · 5,595 Rescuers · 27.99% Long-Stay` | `0 Photos: 62.46% vs 7+ Photos: 17.43% (3.6× Observational Gap)`
- **Narration (42 words)**:
  > "Across fifteen thousand PetFinder.my listings, twenty-eight percent of shelter pets wait over one hundred days—especially adult, injured, and mixed-breed animals. Listings with seven or more photos show a three-point-six-fold lower observational long-stay rate. **FurFund Studio** turns that gap into low-cost fundraising."

---

### Scene 2 — Shelter Triage & Micro-Campaign Queue (`0:22 – 0:48` · 26s)
- **Visual**: Live browser at `/` (**Shelter Triage** — matches `assets/01_shelter_triage.png`).
- **Exact Click Path**:
  1. Point to the top navbar live badge (`CPU Ready · $0 GPU · LIVE ML`).
  2. Use the **`35%` minimum-risk filter slider** (highlighting pets carrying the **`45%+` High Risk badge**), inspect the **Invisible Pet Funding Queue** ranked by *Calibrated Long-Stay Risk × Monthly RM Care Cost*, and click **"Uplift Studio"** on featured pet **Mocha**.
- **On-Screen Callouts**: `Loop 1: Zero-Upload Judge Flow · Calibrated Risk × Monthly RM Care Cost`
- **Narration (42 words)**:
  > "Judges can test everything with zero uploads. On **Shelter Triage**, our eighty-seven-feature LightGBM model scores every pet strictly out-of-fold and ranks overlooked animals by long-stay risk times projected Ringgit care cost. Let's open **Mocha** directly in the **Uplift Studio**."

---

### Scene 3 — Uplift Studio, TreeSHAP & Live Photo Clinic (`0:48 – 1:25` · 37s)
- **Visual**: Live browser at `/studio` (**Uplift Studio** — matches `assets/02_uplift_photo_studio.png`).
- **Exact Click Path**:
  1. Point to **Immutable Traits (Locked)** explaining Age & Shelter-Duration Confounding.
  2. Click **"One-Click Auto-Enhance & Rescore"** in the center **Live Photo Clinic** — show live INT8 ONNX ViT-Tiny Pawpularity score, 12 photo diagnostics, and before/after rescore.
  3. Drag the **Target Photo Count** slider to `6` showing the strictly monotone model-based what-if delta, then toggle **EN / BM** shareable card export (`$0` local templates; optional 5-provider allowlisted BYOK).
- **On-Screen Callouts**: `Loop 2: Exact TreeSHAP + 15 Monotone Levers (23 Traits Locked)` | `5.901 MB INT8 ONNX · 12-Diag AUC 0.87044 · EN/BM Cards`
- **Narration (56 words)**:
  > "In **Uplift Studio**, exact TreeSHAP shows why Mocha faces high risk while locking twenty-three immutable traits against age-and-duration confounding. Clicking **One-Click Auto-Enhance & Rescore** runs our six-megabyte INT8 ONNX Photo Clinic locally on CPU, scoring twelve diagnostics and rescoring enhanced lighting. Monotone sliders preview model-based listing improvements and export bilingual English and Bahasa Melayu donation cards."

---

### Scene 4 — Itemized Sponsoring & Glow-Up Shelter Twins (`1:25 – 1:55` · 30s)
- **Visual**: Live browser at `/donate` (**Donor Micro-Sponsor & Glow-Up** — matches `assets/03_donate_glowup_twins.png`).
- **Exact Click Path**:
  1. On **Tab A · Sponsor Pet**, click **"Fund RM 25"** (Deworming) -> show the simulated SQLite WAL **Transparent Impact Receipt**.
  2. Switch to **Tab B · Glow-Up Charity**, click a preloaded sample (or upload local pet JPEG) -> show free ONNX collectible card, optional `RM 5–10` HD unlock, and 3 visually matched non-self **Shelter Twins** (`[5310, 64]` `64-d` cosine index).
- **On-Screen Callouts**: `Loop 3: Itemized RM 25–180 Care Bills (Simulated Demo Pledges)` | `64-d Cosine Match -> Non-Self Shelter Twins`
- **Narration (49 words)**:
  > "On **Donor Micro-Sponsor**, itemized Ringgit care bills replace vague giving—recording simulated demo pledges in SQLite with instant receipts, ready for Stripe Malaysia, FPX, or DuitNow webhooks in production. Under **Glow-Up Charity**, pet owners score their own pet photo and match three visually similar elevated- or high-risk **Shelter Twins**."

---

### Scene 5 — ML Rigor, Multi-Tier Latency & `$6/mo` Economics (`1:55 – 2:25` · 30s)
- **Visual**: Live browser at `/economics` (`assets/04_ml_rigor_economics.png`), ending on `unit_economics_and_architecture.png` for the final 6s CTA.
- **Exact Click Path**:
  1. Highlight the 5 green **PASS** fail-closed gates (`0.77077` ROC-AUC, `+0.03724` modifiable lift, `0.00905` ECE, `18.82208` 5-fold INT8 ONNX RMSE).
  2. Highlight honest multi-tier CPU measurements (`26.77 ms` offline stage sum; `46.58 ms` live VPS triage & `281.8 MB` live VPS RSS on a 1 vCPU / 1 GiB `$6/mo` server) and the **2-gift break-even** per 1,000 active users.
- **On-Screen Callouts**: `0.77077 OOF ROC-AUC (+0.03724 Lift) · All 5 Gates PASS` | `12.396 MB Bundle · $6/mo per 1k Users · 2 RM 25 Gifts Break-Even`
- **Narration (47 words)**:
  > "Finally, **ML Rigor and Economics** audits everything live: zero-leakage five-fold RescuerID validation reaches zero-point-seven-seven ROC-AUC, passing every SwapGuard and CounterfactualGuard gate. Serving our twelve-point-four-megabyte bundle on a six-dollar CPU VPS—forty-seven milliseconds live triage, two-eighty-two megabytes RAM—breaks even after just two twenty-five-Ringgit donations a month."

---

**Verified Spoken Word Count**: **228 raw words** (~290 expanded spoken words ≈ **2:05–2:20** at 145 wpm + UI transitions -> **~2:25 total**, comfortably under the 3:00 cap).

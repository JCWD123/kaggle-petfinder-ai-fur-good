# FurFund Studio — Design System & UX Specification (`DESIGN.md`)

> Locked **before** writing UI code, per `APP_ARCHITECTURE_GUIDE.md`. Designed specifically for **PetFinder.my — AI Fur Good** judging rubric (**Impact & Viability 30%**, **Functionality & UX 20%**, **Operating Cost 10%**).

---

## 1. Domain Style Anchor
- **Tone**: Warm, trustworthy, humane **Malaysian animal-welfare editorial studio** — clean daylight paper surfaces, warm terracotta rescue energy, deep forest-green funding trust, and crisp typographic hierarchy.
- **Anti-Patterns (Strictly Forbidden)**:
  - NO generic dark-mode / neon-purple "AI slop" gradients.
  - NO cluttered 20-dropdown raw tabular form pretending to be an app.
  - NO fake/hardcoded ML numbers; every score, SHAP bar, counterfactual delta, and latency/cost stat must come live from the backend API.

---

## 2. Semantic Design Tokens

| Token | Hex | Role |
| :--- | :--- | :--- |
| `--bg-canvas` | `#FAF7F2` | Warm archival cream page canvas |
| `--bg-surface` | `#FFFFFF` | Primary cards, studio panels, campaign previews |
| `--bg-subtle` | `#F3EDE3` | Secondary strips, metric badges, filter bars |
| `--border-hairline` | `#E5DDD0` | Subtle warm card & table dividers |
| `--ink-primary` | `#1F2421` | High-contrast charcoal body & headings |
| `--ink-secondary` | `#57605A` | Supporting captions, data provenance notes |
| `--accent-terracotta` | `#C85A32` | Primary CTA ("Fund Milestone", "Run Uplift Studio") |
| `--accent-terracotta-hover` | `#A94825` | Primary button hover |
| `--trust-forest` | `#1F6F54` | Positive uplift delta, verified milestones, funded progress |
| `--risk-urgent` | `#B83227` | High long-stay risk (`P >= 0.45`, AdoptionSpeed 4) |
| `--risk-watch` | `#C97A16` | Moderate risk (`0.25 <= P < 0.45`) |
| `--risk-healthy` | `#2D7A4D` | Lower risk (`P < 0.25`) |

- **Typography**:
  - Headings / Editorial Serif: `Fraunces` (fallback: `Georgia, serif`) for warmth and storytelling credibility.
  - UI & Body Sans: `Plus Jakarta Sans` (fallback: `Inter, system-ui, sans-serif`) for crisp dashboard readability.
  - Tabular Numbers / Economics: `JetBrains Mono` / `tabular-nums` for RM costs, probabilities, latency (`ms`), and SHAP deltas.

---

## 3. Navigation & 3-Loop Information Architecture (3-Click Judge Flow)

Top sticky navigation bar (desktop + mobile drawer) with:
- Brand mark: **FurFund Studio** (*for PetFinder.my Shelters & Rescuers*)
- 4 primary tabs + compact live badge (`CPU <25ms · $0 GPU`):
  1. **Shelter Triage** (`/`): Pre-loaded real PetFinder.my shelter cohorts (`RescuerID` switcher + State/Species/Urgency filters). Shows the **"Invisible Pet Funding Queue"** ranked by *Calibrated Long-Stay Risk × Projected RM Monthly Care Cost*, with one-click **"Open in Uplift Studio"** and **"Bundle Micro-Campaign"**.
  2. **Uplift & Photo Studio** (`/studio`): Interactive 3-column workbench (left: pet profile & photo uploader + 3 one-click preloaded real shelter examples; center: **Live Photo Clinic** with real ONNX Pawpularity score + 12 ML photo diagnostics + client-side auto-crop/exposure/contrast polish + before/after ML rescore; right: **Exact TreeSHAP Risk Waterfall** + **Constrained Counterfactual Uplift Sliders** separating Immutable Traits from Modifiable Listing Factors + **EN / Bahasa Melayu Shareable Donation Card PNG/SVG Exporter** + optional BYOK LLM polish).
  3. **Donor Micro-Sponsor & Glow-Up** (`/donate`):
     - **Tab A — Sponsor an Invisible Pet**: Filter by highest *"Risk-Reduction per RM"*, claim itemized milestones (`RM 25 Deworming`, `RM 80 Vaccination`, `RM 150 Spay/Neuter`, `RM 180 30-Day Boarding`), update SQLite WAL live funding progress, and generate a transparent **Impact Receipt Card**.
     - **Tab B — Glow-Up for Charity (Premium Feature)**: Pet owners upload their own pet's photo -> instant free ONNX Pawpularity score + stylized collectible card -> optional **RM 5–10 Pay-What-You-Want Micro-Donation** prompt that unlocks HD card download and automatically matches their pet with a visually/trait-similar **High-Risk Shelter Twin** (cosine similarity on multimodal embeddings) to sponsor.
  4. **ML Rigor & Unit Economics** (`/economics`): Transparent audit page displaying live `/api/metrics/economics` measurements (p50/p95 CPU latency in `ms`, resident RAM in `MB`, artifact bundle size in `MB`, exact VPS `$4–$5/mo` vs `$0/req` inference math, break-even ROI), frozen `RescuerID` 5-fold CV metrics, `SwapGuard` + `CounterfactualGuard` verification badges, and the empirical **Age-Sterilization Simpson's Paradox** note.

---

## 4. Mandatory UX & Reliability Guardrails
- **Zero-Upload Judge Proofing**: Every tab ships with real pre-loaded PetFinder.my shelter records & images so judges can test Triage -> Counterfactual Uplift -> Photo Clinic -> Donation Card -> Twin Match in **3 clicks without uploading anything**.
- **Strict Input & Timeout Bounds**: Image uploads capped at `8 MB` (`JPEG/PNG/WEBP`), inference timeout `<= 10s`, clean inline validation and graceful fallback states (skeleton loaders, empty filter reset, clear non-technical error messages).
- **Mobile & Desktop Responsive**: 3-column desktop workbench gracefully stacks to 1-column mobile cards (`>= 375px` viewport cleanly verified via headless browser check).
- **Live Health & Smoke Contract**: `GET /health` reports model readiness, artifact sizes, dataset catalog row count, and SQLite WAL status.

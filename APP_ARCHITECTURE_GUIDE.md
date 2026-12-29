# PetFinder.my — AI Fur Good: Enterprise Application Engineering & Architecture Guide

> Distilled from real production/demo stacks (`ARCHON`, `ArbiSmart`, `sf_online`, `GEO`) + modern cloud SaaS engineering standards, tailored specifically for the **Kaggle `petfinder-ai-fur-good` Research Hackathon** judging rubric (**Impact**, **Real ML Integration**, **Cost Efficiency**, **Live UX**).

---

## 1. Architectural Decisions (Avoid Over-Engineering, Maximize Cost Efficiency)

| Layer | Recommended Choice for `petfinder-ai-fur-good` | Why (Derived from `sf_online` / `ArbiSmart` / `ARCHON`) |
| :--- | :--- | :--- |
| **Backend API** | **Python FastAPI + Uvicorn + Pydantic v2** | Keeps web API and ML/ONNX inference in **one lean process** (like `sf_online`, only ~6–12 core deps), avoiding `ARCHON`'s heavy multi-DB footprint (PG+Mongo+Redis+Zep) that burns RAM and hurts Cost Efficiency. |
| **Storage / State** | **SQLite (WAL mode) + Precomputed Parquet/Arrow** | Zero external DB cost, sub-ms local reads for `petfinder-adoption-prediction` shelter catalog + campaign drafts; trivial to migrate to Postgres if scaled post-hackathon. |
| **ML Serving** | **Tiered CPU-First Cascade (`LightGBM / ONNX / Distilled Vision`)** | Borrowed from `ArbiSmart`'s multi-tier pipeline: fast deterministic/tabular/ONNX scoring on CPU (`<20 ms/pet`, `$0` GPU hosting fee). Precompute dataset-wide scores offline; run live interactive uploads via lightweight ONNX Runtime. |
| **LLM / Copy Assist** | **Cache-First + Structured Templates + Optional BYOK/Rate-Limited Endpoint** | Never depend on expensive per-request cloud LLM calls for core scoring. Keep live demo 100% functional even with zero paid LLM keys via deterministic ML-grounded insight templates + cached examples. |
| **Frontend & UI** | **Design-System-First (`DESIGN.md` before coding)** — **Next.js / React + Tailwind** (or lightweight SSR + HTMX/Tailwind) | Adopted from `sf_online/DESIGN.md`: define exact color tokens, typography scale, and 3-column workbench layout *before* writing components. Use standard web browser UI (NOT WeChat/uni-app, since Kaggle judges test in desktop/mobile browsers). |
| **Deployment** | **Dockerized Single-Service + HTTPS Reverse Proxy** (`Nginx + Let's Encrypt` on VPS or HF Spaces / Cloud Run) | Reuse proven `Nginx + Certbot` HTTPS pattern from `sf-us` (with `/health` probe, rate limiting, and non-root execution) so judges always get a fast, reliable live URL. |

---

## 2. Non-Negotiable Production & Hackathon Hygiene Rules

1. **Zero Secret Leaks**:
   - NEVER commit API keys, DB credentials, or tokens into `.yaml`, `.json`, or notebooks (strictly `.env` / environment variables + `.env.example` committed).
2. **Design System First (`DESIGN.md`)**:
   - Before writing UI pages, lock `DESIGN.md` with: Domain Style Anchor (warm, trustworthy animal-welfare editorial UI — NOT generic dark-purple AI slop), semantic color tokens (`bg`, `surface`, `ink`, `accent`, `urgent/risk`, `adoptable`), responsive desktop+mobile layout, and crisp empty/loading/error states.
3. **Graceful Degradation & Judge Proofing**:
   - Every external call (image upload, optional LLM copy polish, share card export) must have strict timeouts (`<= 10s`), size limits, safe fallbacks, and pre-loaded real shelter pet examples from `petfinder-adoption-prediction` so a judge can test the full workflow in **3 clicks without uploading anything**.
4. **Transparent Unit Economics (Required by Judges)**:
   - Measure and display real latency (`ms`), memory (`MB`), and estimated monthly hosting cost per 1,000 shelter listings (`$0–$5/mo` CPU tier vs. expected fundraising lift).
5. **Observability & Automated Smoke Gate**:
   - Expose `GET /health` returning model/data readiness; add API schema/contract tests (`pytest` + `TestClient`) and headless browser E2E smoke checks (`orca` browser or Playwright) covering the full user flow before submission.

---

## 3. Note on Multi-Project Language Choice (Not for PetFinder, for `GEO + Name That LLM` SaaS)

- For **multi-tenant, high-concurrency SaaS (`GEO + NTL`)**: **Go** (`chi`/`gin`/`fiber` + `pgx`/`sqlc` + `asynq`) is the ideal **Control Plane & Multi-Tenant Gateway** (fast compile, low memory, strong concurrency, matches existing `/root/projects/geo`), paired with **Python GPU/ONNX workers** for ML inference.
- **Standard Rust** (`axum`/`tokio`) is production-viable for ultra-high-throughput stateless APIs (as Anthropic did for Messages API), whereas **Anthropic's `Rattle`** is an unmaintained formal-verification research preview and **must not** be used for production backends.

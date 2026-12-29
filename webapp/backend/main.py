"""FurFund Studio — Lean Single-Process FastAPI Backend + SPA Host."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .config import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_FRONTEND_DIST,
    MAX_UPLOAD_BYTES,
    STANDARD_MILESTONES,
)
from .db import FurFundDB
from .image_utils import (
    load_resized_jpeg,
    make_placeholder_svg,
    resolve_pet_image_path,
    validate_pet_id,
)
from .ml_engine import FurFundMLEngine
from .schemas import (
    CampaignsResponse,
    CopyPolishRequest,
    CopyPolishResponse,
    EconomicsMetricsResponse,
    HealthResponse,
    PetDetailResponse,
    PetListResponse,
    PledgeCreateRequest,
    PledgeResponse,
    RescuerSummary,
    ScorePetRequest,
    ScorePetResponse,
    ScorePhotoResponse,
)


def _deterministic_bilingual_copy(req: CopyPolishRequest) -> CopyPolishResponse:
    age_str = f"{req.age_months}-month-old" if req.age_months < 24 else f"{req.age_months // 12}-year-old"
    age_bm = f"berusia {req.age_months} bulan" if req.age_months < 24 else f"berusia {req.age_months // 12} tahun"
    needs = ", ".join(req.top_needs[:3]) if req.top_needs else "vaccination, deworming, and shelter meals"
    risk_pct = int(round(req.prob_long_stay * 100))

    headline_en = f"Help {req.pet_name} Be Seen — {req.breed_name} Waiting in {req.state_name}"
    caption_en = (
        f"Meet {req.pet_name}, a {age_str} {req.breed_name} ({req.type_name.lower()}) currently cared for in {req.state_name}. "
        f"Our FurFund triage model flags a {risk_pct}% risk of a long 100+ day shelter stay unless we boost visibility and vet care. "
        f"Every itemized micro-gift (starting from RM 25) directly covers {needs} with a transparent impact receipt."
    )
    headline_bm = f"Bantu {req.pet_name} Ditemui — {req.breed_name} Menanti di {req.state_name}"
    caption_bm = (
        f"Kenali {req.pet_name}, seekor {req.type_name.lower()} {req.breed_name} {age_bm} di bawah jagaan penyelamat {req.state_name}. "
        f"Model FurFund menganggarkan risiko tinggal lama melebihi 100 hari sebanyak {risk_pct}%. "
        f"Sumbangan mikro serendah RM 25 membantu menampung kos rawatan ({needs}) dengan resit impak telus."
    )
    cta_line = f"Sponsor RM 25 or share {req.pet_name}'s PetFinder.my profile today · Taja RM 25 atau kongsi hari ini."
    return CopyPolishResponse(
        source="deterministic_ml_template",
        headline_en=headline_en,
        caption_en=caption_en,
        headline_bm=headline_bm,
        caption_bm=caption_bm,
        cta_line=cta_line,
        cost_usd=0.0,
        note="Generated locally at $0 cost from ML risk & milestone signals (no external API key required).",
    )


def create_app(
    *,
    artifacts_dir: Path | None = None,
    data_dir: Path | None = None,
    db_path: Path | None = None,
    frontend_dist: Path | None = None,
) -> FastAPI:
    art_dir = Path(artifacts_dir) if artifacts_dir is not None else DEFAULT_ARTIFACTS_DIR
    dat_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    sql_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    dist_dir = Path(frontend_dist) if frontend_dist is not None else DEFAULT_FRONTEND_DIST

    app = FastAPI(
        title="FurFund Studio API",
        version="1.0.0",
        description="CPU-first ML fundraising, triage, photo clinic, and micro-sponsorship studio for PetFinder.my shelters.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    db = FurFundDB(sql_path)
    engine = FurFundMLEngine(art_dir, dat_dir)
    app.state.db = db
    app.state.engine = engine
    app.state.data_dir = dat_dir
    app.state.frontend_dist = dist_dir

    # ------------------------------------------------------------------
    # Health & Telemetry
    # ------------------------------------------------------------------
    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_loaded=engine.model_loaded,
            mode=engine.mode,  # type: ignore[arg-type]
            catalog_count=len(engine.catalog_df),
            bundle_mb=engine.bundle_mb,
            uptime_s=round(time.monotonic() - engine.start_time, 1),
            sqlite_wal=db.wal_enabled,
            artifacts_dir=str(engine.artifacts_dir),
            data_dir_available=dat_dir.exists(),
        )

    @app.get("/api/metrics/economics", response_model=EconomicsMetricsResponse)
    def metrics_economics() -> EconomicsMetricsResponse:
        return EconomicsMetricsResponse(**engine.get_economics(sqlite_wal=db.wal_enabled))

    # ------------------------------------------------------------------
    # Catalog & Safe Image Serving
    # ------------------------------------------------------------------
    @app.get("/api/catalog/rescuers", response_model=list[RescuerSummary])
    def catalog_rescuers(limit: int = Query(default=25, ge=1, le=100)) -> list[RescuerSummary]:
        return [RescuerSummary(**r) for r in engine.list_rescuers(limit=limit)]

    @app.get("/api/catalog/pets", response_model=PetListResponse)
    def catalog_pets(
        rescuer_id: str | None = Query(default=None),
        state: str | None = Query(default=None),
        pet_type: int | None = Query(default=None, ge=1, le=2),
        min_risk: float | None = Query(default=None, ge=0.0, le=1.0),
        search: str | None = Query(default=None, max_length=80),
        sort_by: str = Query(default="funding_priority"),
        limit: int = Query(default=24, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        care_multiplier: float = Query(default=1.0, ge=0.5, le=3.0),
    ) -> PetListResponse:
        funded_map = db.get_pet_funding_map()
        res = engine.query_pets(
            rescuer_id=rescuer_id,
            state=state,
            pet_type=pet_type,
            min_risk=min_risk,
            search=search,
            sort_by=sort_by,
            limit=limit,
            offset=offset,
            care_multiplier=care_multiplier,
            funded_map=funded_map,
        )
        return PetListResponse(**res)

    @app.get("/api/catalog/pets/{pet_id}", response_model=PetDetailResponse)
    def catalog_pet_detail(
        pet_id: str,
        care_multiplier: float = Query(default=1.0, ge=0.5, le=3.0),
    ) -> PetDetailResponse:
        try:
            safe_id = validate_pet_id(pet_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        row = engine.pet_lookup.get(safe_id)
        if not row:
            raise HTTPException(status_code=404, detail=f"Pet '{safe_id}' not found in catalog.")

        funded_map = db.get_pet_funding_map()
        pet_card = engine._row_to_pet_card(row, funded_map=funded_map, care_multiplier=care_multiplier)

        def _opt_float(val: Any) -> float | None:
            if val is None:
                return None
            try:
                f = float(val)
                return None if f != f else f
            except (TypeError, ValueError):
                return None

        score_res = engine.score_pet(
            {
                "name": pet_card["name"],
                "type": pet_card["type"],
                "age": pet_card["age"],
                "breed1": pet_card["breed1"],
                "breed2": int(row.get("Breed2", 0) or 0),
                "gender": pet_card["gender"],
                "color1": pet_card["color1"],
                "color2": int(row.get("Color2", 0) or 0),
                "color3": int(row.get("Color3", 0) or 0),
                "maturity_size": pet_card["maturity_size"],
                "fur_length": pet_card["fur_length"],
                "vaccinated": pet_card["vaccinated"],
                "dewormed": pet_card["dewormed"],
                "sterilized": pet_card["sterilized"],
                "health": pet_card["health"],
                "quantity": pet_card["quantity"],
                "state": pet_card["state"],
                "fee": pet_card["fee"],
                "photo_amt": pet_card["photo_amt"],
                "video_amt": int(row.get("VideoAmt", 0) or 0),
                "description": pet_card["description"],
                "pawpularity_score": pet_card["pawpularity_score"],
                "photo_blur_prob": _opt_float(row.get("photo_blur_prob")),
                "photo_occlusion_prob": _opt_float(row.get("photo_occlusion_prob")),
                "photo_eyes_prob": _opt_float(row.get("photo_eyes_prob")),
                "photo_face_prob": _opt_float(row.get("photo_face_prob")),
                "photo_near_prob": _opt_float(row.get("photo_near_prob")),
                "photo_cv_sharpness": _opt_float(row.get("photo_cv_sharpness")),
                "photo_cv_brightness": _opt_float(row.get("photo_cv_brightness")),
                "care_cost_multiplier": care_multiplier,
            }
        )

        ms_funded, recent_pledges = db.get_pet_milestone_breakdown(safe_id)
        milestones = []
        for m in STANDARD_MILESTONES:
            f_amt = ms_funded.get(m["id"], 0.0)
            milestones.append(
                {
                    **m,
                    "funded_rm": f_amt,
                    "is_funded": f_amt >= m["amount_rm"],
                }
            )

        photo_diag = {
            "blur": round(_opt_float(row.get("photo_blur_prob")) or 0.18, 3),
            "occlusion": round(_opt_float(row.get("photo_occlusion_prob")) or 0.22, 3),
            "eyes": round(_opt_float(row.get("photo_eyes_prob")) or 0.65, 3),
            "face": round(_opt_float(row.get("photo_face_prob")) or 0.72, 3),
            "near": round(_opt_float(row.get("photo_near_prob")) or 0.58, 3),
            "sharpness": round(_opt_float(row.get("photo_cv_sharpness")) or 5.5, 2),
            "brightness": round(_opt_float(row.get("photo_cv_brightness")) or 0.47, 3),
        }

        return PetDetailResponse(
            mode=engine.mode,  # type: ignore[arg-type]
            pet=pet_card,  # type: ignore[arg-type]
            photo_diagnostics=photo_diag,
            shap_base_value=score_res["shap_base_value"],
            shap_contributions=score_res["shap_contributions"],
            counterfactual=score_res["counterfactual"],
            milestones=milestones,  # type: ignore[arg-type]
            recent_pledges=recent_pledges,
        )

    @app.get("/api/images/{pet_id:path}")
    def serve_pet_image(
        pet_id: str,
        w: int = Query(default=560, ge=120, le=1200),
    ) -> Response:
        # Strict PetID validation blocks path traversal (../, slashes, encoded dots, etc.)
        try:
            safe_id = validate_pet_id(pet_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid PetID: alphanumeric characters only.") from exc

        row = engine.pet_lookup.get(safe_id)
        photo_amt = int(row.get("PhotoAmt", 0)) if row else 0
        pet_name = str(row.get("Name") or "Shelter Pet") if row else "Shelter Pet"
        pet_type = int(row.get("Type", 1)) if row else 1
        relpath = str(row.get("primary_image_relpath") or "") if row else None

        if photo_amt > 0 or row is None:
            img_path = resolve_pet_image_path(dat_dir, safe_id, relpath=relpath)
            if img_path is not None:
                data = load_resized_jpeg(str(img_path), max_width=w)
                return Response(
                    content=data,
                    media_type="image/jpeg",
                    headers={"Cache-Control": "public, max-age=86400"},
                )

        svg = make_placeholder_svg(pet_name, pet_type=pet_type, photo_amt=photo_amt)
        return Response(
            content=svg,
            media_type="image/svg+xml",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    # ------------------------------------------------------------------
    # Live ML Scoring Endpoints
    # ------------------------------------------------------------------
    @app.post("/api/score/pet", response_model=ScorePetResponse)
    def score_pet(req: ScorePetRequest) -> ScorePetResponse:
        res = engine.score_pet(req.model_dump())
        return ScorePetResponse(**res)

    @app.post("/api/score/photo", response_model=ScorePhotoResponse)
    async def score_photo(
        file: UploadFile | None = File(default=None),
        sample_pet_id: str | None = Form(default=None),
        auto_enhance: bool = Form(default=False),
    ) -> ScorePhotoResponse:
        raw_bytes: bytes | None = None

        if file is not None:
            # Read in chunks with strict 8 MB hard limit
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = await file.read(1024 * 256)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Uploaded image exceeds the 8 MB size limit. Please upload a smaller JPEG, PNG, or WEBP file.",
                    )
                chunks.append(chunk)
            raw_bytes = b"".join(chunks)
            if not raw_bytes:
                raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        elif sample_pet_id:
            try:
                safe_id = validate_pet_id(sample_pet_id)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="Invalid sample_pet_id format.") from exc
            row = engine.pet_lookup.get(safe_id)
            relpath = str(row.get("primary_image_relpath") or "") if row else None
            img_path = resolve_pet_image_path(dat_dir, safe_id, relpath=relpath)
            if img_path is None:
                raise HTTPException(status_code=404, detail="Sample shelter pet has no local photo on disk.")
            raw_bytes = img_path.read_bytes()
        else:
            raise HTTPException(status_code=400, detail="Provide either an image file upload or sample_pet_id.")

        try:
            res = engine.score_photo(raw_bytes, auto_enhance=auto_enhance)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ScorePhotoResponse(**res)

    # ------------------------------------------------------------------
    # Optional Strictly BYOK Copy Polish (Zero Key Storage, $0 Default)
    # ------------------------------------------------------------------
    @app.post("/api/copy/polish", response_model=CopyPolishResponse)
    async def copy_polish(req: CopyPolishRequest) -> CopyPolishResponse:
        fallback = _deterministic_bilingual_copy(req)
        api_key = (req.api_key or "").strip()
        if not api_key:
            return fallback

        base_url = (req.base_url or "https://api.openai.com/v1").rstrip("/")
        model_name = (req.model or "gpt-4o-mini").strip()
        prompt = (
            "Write warm, honest, concise PetFinder.my shelter fundraising copy in both English and Bahasa Melayu. "
            "Return strict JSON with keys: headline_en, caption_en, headline_bm, caption_bm, cta_line.\n"
            f"Pet: {req.pet_name} ({req.breed_name} {req.type_name}, {req.age_months} months, {req.state_name}).\n"
            f"Calibrated long-stay risk: {int(round(req.prob_long_stay * 100))}%.\n"
            f"Needs: {', '.join(req.top_needs) or 'medical checkup & shelter food'}.\n"
            f"Existing draft: {req.draft_text[:400]}"
        )
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(
                    f"{base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model_name,
                        "temperature": 0.5,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {"role": "system", "content": "You are a humane Malaysian animal-welfare copywriter."},
                            {"role": "user", "content": prompt},
                        ],
                    },
                )
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                parsed = json.loads(content)
                return CopyPolishResponse(
                    source="byok_llm",
                    headline_en=str(parsed.get("headline_en") or fallback.headline_en),
                    caption_en=str(parsed.get("caption_en") or fallback.caption_en),
                    headline_bm=str(parsed.get("headline_bm") or fallback.headline_bm),
                    caption_bm=str(parsed.get("caption_bm") or fallback.caption_bm),
                    cta_line=str(parsed.get("cta_line") or fallback.cta_line),
                    cost_usd=0.0004,
                    note="Polished via your BYOK endpoint (key used in memory only, never logged or saved).",
                )
        except Exception:
            return CopyPolishResponse(
                **{
                    **fallback.model_dump(),
                    "note": "BYOK endpoint unavailable or timed out within 10s; gracefully fell back to $0 ML-grounded bilingual template.",
                }
            )

    # ------------------------------------------------------------------
    # SQLite WAL Micro-Sponsorship Campaigns & Pledges
    # ------------------------------------------------------------------
    @app.get("/api/campaigns", response_model=CampaignsResponse)
    def list_campaigns(limit: int = Query(default=30, ge=1, le=100)) -> CampaignsResponse:
        return CampaignsResponse(**db.list_campaigns_and_pledges(limit=limit))

    @app.post("/api/campaigns/pledge", response_model=PledgeResponse)
    def create_pledge(req: PledgeCreateRequest) -> PledgeResponse:
        if req.pet_id:
            try:
                validate_pet_id(req.pet_id)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        receipt = db.record_pledge(
            pet_id=req.pet_id,
            pet_name=req.pet_name,
            rescuer_id=req.rescuer_id,
            campaign_id=req.campaign_id,
            milestone_id=req.milestone_id,
            milestone_label=req.milestone_label,
            amount_rm=req.amount_rm,
            donor_name=req.donor_name,
            pledge_type=req.pledge_type,
            note=req.note,
            bundled_pet_ids=req.bundled_pet_ids,
        )
        return PledgeResponse(status="recorded", receipt=receipt)  # type: ignore[arg-type]

    # ------------------------------------------------------------------
    # Compiled React/Vite SPA Static Serving (Single-Process Deployment)
    # ------------------------------------------------------------------
    assets_dir = dist_dir / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="spa-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str) -> Response:
        if full_path.startswith("api/") or full_path == "api" or full_path == "health":
            return JSONResponse(status_code=404, content={"detail": "Not found"})
        if dist_dir.exists():
            candidate = (dist_dir / full_path).resolve()
            try:
                candidate.relative_to(dist_dir.resolve())
                if candidate.is_file():
                    return FileResponse(str(candidate))
            except ValueError:
                pass
            index_file = dist_dir / "index.html"
            if index_file.exists():
                return FileResponse(str(index_file))
        return JSONResponse(
            status_code=200,
            content={
                "app": "FurFund Studio API",
                "mode": engine.mode,
                "docs": "/docs",
                "note": "Frontend SPA not yet built; run `npm ci && npm run build` inside webapp/frontend/.",
            },
        )

    return app


app = create_app()

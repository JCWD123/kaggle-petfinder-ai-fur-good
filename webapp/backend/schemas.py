"""Pydantic v2 API schemas matching MODEL_CONTRACT.md and Red-Team security hardening."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field, ConfigDict


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "degraded_unready"]
    model_loaded: bool
    mode: Literal["live_ml", "demo_fallback"]
    all_gates_pass: bool | None = None
    require_live_ml: bool = False
    catalog_count: int
    bundle_mb: float
    uptime_s: float
    sqlite_wal: bool
    artifacts_dir: str
    data_dir_available: bool
    reason: str | None = None


class ShapFactor(BaseModel):
    feature: str
    label: str
    group: Literal["immutable", "modifiable"]
    shap_value: float
    current_value: Any


class MilestoneItem(BaseModel):
    id: str
    label: str
    label_bm: str
    amount_rm: float
    care_scope: str
    description: str
    funded_rm: float = 0.0
    is_funded: bool = False


class RescuerSummary(BaseModel):
    rescuer_id: str
    display_name: str
    pet_count: int
    high_risk_count: int
    avg_long_stay_risk: float
    total_monthly_rm_at_risk: float
    dominant_state: str
    dog_count: int
    cat_count: int
    sample_pet_ids: list[str]


class PetCard(BaseModel):
    pet_id: str
    rescuer_id: str
    name: str
    type: int
    type_name: str
    age: int
    breed1: int
    breed2: int = 0
    breed_name: str
    gender: int
    gender_name: str
    color1: int
    color2: int = 0
    color3: int = 0
    color_name: str
    maturity_size: int
    fur_length: int
    vaccinated: int
    dewormed: int
    sterilized: int
    health: int
    health_name: str
    quantity: int
    fee: float
    state: int
    state_name: str
    photo_amt: int
    video_amt: int = 0
    description: str
    image_url: str
    has_image: bool
    prob_long_stay: float
    pred_speed_class: int
    expected_stay_days: float
    est_monthly_care_rm: float
    funding_priority_score: float
    risk_per_100rm: float = 0.0
    pawpularity_score: float | None = None
    modifiable_uplift_potential: float
    urgency_tier: Literal["urgent", "watch", "healthy"]
    funded_rm: float = 0.0
    goal_rm: float = 435.0
    top_risk_factors: list[ShapFactor] = Field(default_factory=list)


class PetListResponse(BaseModel):
    mode: Literal["live_ml", "demo_fallback"]
    total: int
    limit: int
    offset: int
    items: list[PetCard]
    featured_examples: list[PetCard] = Field(default_factory=list)
    available_states: list[str] = Field(default_factory=list)


class CounterfactualRecommendation(BaseModel):
    lever: str
    label: str
    current_value: Any
    target_value: Any
    estimated_risk_delta: float
    action_tip: str


class CounterfactualResult(BaseModel):
    baseline_prob: float
    simulated_prob: float
    risk_delta: float
    signed_change_pts: float
    relative_drop_pct: float
    immutable_locked: list[str]
    modifiable_changes: dict[str, Any]
    recommendations: list[CounterfactualRecommendation]
    simpsons_paradox_note: str


class PetDetailResponse(BaseModel):
    mode: Literal["live_ml", "demo_fallback"]
    pet: PetCard
    photo_diagnostics: dict[str, float | None]
    shap_base_value: float
    shap_contributions: list[ShapFactor]
    counterfactual: CounterfactualResult
    milestones: list[MilestoneItem]
    recent_pledges: list[dict[str, Any]] = Field(default_factory=list)


class ScorePetRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    # When pet_id is supplied, backend hydrates ALL 87 features from shelter_catalog.parquet
    # and applies only explicitly non-None overrides below (P0-4).
    pet_id: str | None = None
    name: str | None = None
    # Immutable biological / clinical traits
    type: int | None = Field(default=None, ge=1, le=2)
    age: int | None = Field(default=None, ge=0, le=300)
    breed1: int | None = None
    breed2: int | None = None
    gender: int | None = Field(default=None, ge=1, le=3)
    color1: int | None = None
    color2: int | None = None
    color3: int | None = None
    maturity_size: int | None = Field(default=None, ge=1, le=4)
    fur_length: int | None = Field(default=None, ge=1, le=3)
    vaccinated: int | None = Field(default=None, ge=1, le=3)
    dewormed: int | None = Field(default=None, ge=1, le=3)
    sterilized: int | None = Field(default=None, ge=1, le=3)
    health: int | None = Field(default=None, ge=1, le=3)
    quantity: int | None = Field(default=None, ge=1, le=20)
    state: int | None = None
    # Modifiable listing factors (canonical units)
    fee: float | None = Field(default=None, ge=0.0, le=5000.0)
    photo_amt: int | None = Field(default=None, ge=0, le=30)
    video_amt: int | None = Field(default=None, ge=0, le=10)
    description: str | None = None
    sent_score: float | None = None
    sent_magnitude: float | None = None
    sent_n_sentences: float | None = None
    pawpularity_score: float | None = Field(default=None, ge=0.0, le=100.0)
    photo_subject_focus_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    photo_eyes_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    photo_face_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    photo_near_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    photo_action_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    photo_accessory_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    photo_group_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    photo_collage_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    photo_human_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    photo_occlusion_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    photo_info_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    photo_blur_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    # Canonical OpenCV units matching src/ml/vision_preprocess.py
    photo_cv_sharpness: float | None = Field(default=None, ge=0.0, le=20.0)
    photo_cv_brightness: float | None = Field(default=None, ge=0.0, le=1.0)
    photo_cv_contrast: float | None = Field(default=None, ge=0.0, le=1.0)
    photo_cv_saturation: float | None = Field(default=None, ge=0.0, le=1.0)
    photo_cv_aspect_ratio: float | None = Field(default=None, ge=0.05, le=20.0)
    photo_cv_edge_density: float | None = Field(default=None, ge=0.0, le=1.0)
    # Strict isolated counterfactual levers (None = leave lever untouched; no cross-lever mutation!)
    sim_photo_amt: int | None = Field(default=None, ge=0, le=30)
    sim_pawpularity_score: float | None = Field(default=None, ge=0.0, le=100.0)
    sim_resolve_unknown_medical: bool | None = None
    sim_add_story_and_cta: bool | None = None
    sim_fee: float | None = Field(default=None, ge=0.0, le=5000.0)
    care_cost_multiplier: float = Field(default=1.0, ge=0.5, le=3.0)


class ScorePetResponse(BaseModel):
    mode: Literal["live_ml", "demo_fallback"]
    latency_ms: float
    prob_long_stay: float
    pred_speed_class: int
    expected_stay_days: float
    est_monthly_care_rm: float
    funding_priority_score: float
    urgency_tier: Literal["urgent", "watch", "healthy"]
    shap_base_value: float
    shap_contributions: list[ShapFactor]
    counterfactual: CounterfactualResult


class PhotoDiagnosticItem(BaseModel):
    name: str
    probability: float
    status: Literal["good", "warning", "issue"]
    tip: str


class ShelterTwinMatch(BaseModel):
    pet_id: str
    name: str
    type_name: str
    breed_name: str
    age: int
    state_name: str
    prob_long_stay: float
    est_monthly_care_rm: float
    similarity_score: float
    image_url: str
    recommended_milestone_rm: float = 25.0
    match_reason: str


class ScorePhotoResponse(BaseModel):
    mode: Literal["live_ml", "demo_fallback"]
    latency_ms: float
    pawpularity_score: float
    diagnostics: list[PhotoDiagnosticItem]
    diagnostics_map: dict[str, float]
    diagnostics_features: dict[str, float] = Field(default_factory=dict)
    cv_metrics: dict[str, float]
    auto_enhanced: bool = False
    enhanced_pawpularity_score: float | None = None
    pawpularity_delta: float | None = None
    enhanced_diagnostics: list[PhotoDiagnosticItem] | None = None
    enhanced_diagnostics_features: dict[str, float] | None = None
    enhanced_cv_metrics: dict[str, float] | None = None
    enhanced_image_base64: str | None = None
    enhancement_notes: list[str] = Field(default_factory=list)
    shelter_twins: list[ShelterTwinMatch] = Field(default_factory=list)


class PledgeAllocation(BaseModel):
    pet_id: str
    amount_rm: float = Field(gt=0.0, le=50000.0)


class PledgeCreateRequest(BaseModel):
    pet_id: str | None = None
    pet_name: str = "Shelter Pet"
    rescuer_id: str | None = None
    campaign_id: str | None = None
    milestone_id: str = "deworming"
    milestone_label: str = "Deworming & Flea Care"
    amount_rm: float = Field(gt=0.0, le=50000.0)
    donor_name: str = Field(default="Kind Malaysian Donor", max_length=80)
    pledge_type: Literal["milestone", "glow_up", "campaign_bundle"] = "milestone"
    note: str = Field(default="", max_length=280)
    bundled_pet_ids: list[str] = Field(default_factory=list)
    allocations: list[PledgeAllocation] = Field(default_factory=list)


class ImpactReceipt(BaseModel):
    receipt_id: str
    timestamp_utc: str
    pet_id: str | None
    pet_name: str
    milestone_id: str
    milestone_label: str
    amount_rm: float
    donor_name: str
    pledge_type: str
    allocations: list[dict[str, Any]] = Field(default_factory=list)
    pet_total_funded_rm: float
    pet_goal_rm: float
    verified_storage: Literal["sqlite_wal"] = "sqlite_wal"
    transparency_note: str


class PledgeResponse(BaseModel):
    status: Literal["recorded"]
    receipt: ImpactReceipt


class CampaignsResponse(BaseModel):
    total_pledged_rm: float
    total_pledges: int
    unique_pets_funded: int
    sqlite_wal: bool
    campaigns: list[dict[str, Any]]
    recent_pledges: list[dict[str, Any]]


class CopyPolishRequest(BaseModel):
    # Extra fields forbidden so arbitrary URLs (base_url / api_base_url) fail with 422 (P0-1)
    model_config = ConfigDict(extra="forbid")

    pet_name: str = "Shelter Pet"
    type_name: str = "Dog"
    breed_name: str = "Mixed Breed"
    age_months: int = 12
    state_name: str = "Selangor"
    prob_long_stay: float = 0.5
    top_needs: list[str] = Field(default_factory=list)
    draft_text: str = ""
    language: Literal["en", "bm", "both"] = "both"
    # Strictly allowlisted BYOK provider enum — zero client-controlled URLs!
    provider: Literal["openai", "openrouter", "groq", "deepseek", "gemini_openai"] | None = None
    api_key: str | None = None
    model: str | None = Field(default=None, max_length=80)


class CopyPolishResponse(BaseModel):
    source: Literal["deterministic_ml_template", "byok_llm"]
    provider: str | None = None
    headline_en: str
    caption_en: str
    headline_bm: str
    caption_bm: str
    cta_line: str
    cost_usd: float
    note: str


class EconomicsMetricsResponse(BaseModel):
    mode: Literal["live_ml", "demo_fallback"]
    live_ml_failure_reason: str | None = None
    latency_ms: dict[str, float | int | None]
    rss_memory_mb: float
    bundle_mb: float
    catalog_count: int
    hosting_economics: dict[str, Any]
    cv_audit: dict[str, Any]
    cpu_benchmark: dict[str, Any] = Field(default_factory=dict)
    simpsons_paradox_note: str
    sqlite_wal: bool
    uptime_s: float

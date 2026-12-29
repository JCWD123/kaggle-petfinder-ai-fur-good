"""Configuration and canonical domain constants for FurFund Studio."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
WEBAPP_DIR = Path(__file__).resolve().parents[1]

DEFAULT_ARTIFACTS_DIR = Path(
    os.environ.get(
        "FURFUND_ARTIFACTS_DIR",
        r"D:\kaggle-petfinder-ai-fur-good\artifacts\release"
        if Path(r"D:\kaggle-petfinder-ai-fur-good\artifacts\release").exists()
        else str(REPO_ROOT / "artifacts" / "release"),
    )
)

DEFAULT_DATA_DIR = Path(
    os.environ.get(
        "PETFINDER_DATA_DIR",
        r"D:\kaggle-data\petfinder-ai-fur-good",
    )
)

DEFAULT_DB_PATH = Path(
    os.environ.get(
        "FURFUND_DB_PATH",
        str(REPO_ROOT / ".local" / "furfund.db"),
    )
)

DEFAULT_FRONTEND_DIST = Path(
    os.environ.get(
        "FURFUND_FRONTEND_DIST",
        str(WEBAPP_DIR / "frontend" / "dist"),
    )
)

DEFAULT_REQUIRE_LIVE_ML = os.environ.get("FURFUND_REQUIRE_LIVE_ML", "false").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

MAX_UPLOAD_BYTES = 8 * 1024 * 1024  # 8 MB hard limit per DESIGN.md & MODEL_CONTRACT.md
MAX_IMAGE_PIXELS = 25_000_000       # Decompression-bomb guard (~5000x5000 max)
INFERENCE_TIMEOUT_SECONDS = 10.0    # Hard SLA deadline per APP_ARCHITECTURE_GUIDE.md
MAX_CONCURRENT_SCORES = 4           # Bounded thread concurrency

ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "WEBP"}
ALLOWED_IMAGE_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
}

# Strict server-controlled HTTPS BYOK provider allowlist (SSRF prevention — P0-1)
ALLOWED_BYOK_PROVIDERS: dict[str, dict[str, str]] = {
    "openai": {
        "label": "OpenAI",
        "url": "https://api.openai.com/v1/chat/completions",
        "default_model": "gpt-4o-mini",
    },
    "openrouter": {
        "label": "OpenRouter",
        "url": "https://openrouter.ai/api/v1/chat/completions",
        "default_model": "openai/gpt-4o-mini",
    },
    "groq": {
        "label": "Groq",
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "default_model": "llama-3.1-8b-instant",
    },
    "deepseek": {
        "label": "DeepSeek",
        "url": "https://api.deepseek.com/v1/chat/completions",
        "default_model": "deepseek-chat",
    },
    "gemini_openai": {
        "label": "Google Gemini (OpenAI-compat)",
        "url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "default_model": "gemini-2.0-flash",
    },
}

# All 7 release files + manifest.json required for verified fail-closed live_ml mode (P0-3)
REQUIRED_RELEASE_FILES = (
    "pawpularity_vision.onnx",
    "lgbm_long_stay.txt",
    "lgbm_long_stay_calibrator.json",
    "lgbm_adoption_speed.txt",
    "text_pipeline.json",
    "shelter_catalog.parquet",
    "twin_index.npz",
)

REQUIRED_MANIFEST_GATES = (
    "rescuer_zero_leakage",
    "swapguard_pass",
    "counterfactual_guard_pass",
    "pawpularity_swapguard_pass",
    "all_gates_pass",
)

PAWPULARITY_DIAGNOSTICS = [
    "Subject Focus",
    "Eyes",
    "Face",
    "Near",
    "Action",
    "Accessory",
    "Group",
    "Collage",
    "Human",
    "Occlusion",
    "Info",
    "Blur",
]

# Strict Immutable vs Modifiable Feature Split (Anti-Simpson's-Paradox Guard)
IMMUTABLE_FEATURES = [
    "Type",
    "Age",
    "age_log1p",
    "age_bucket",
    "Breed1",
    "Breed2",
    "is_mixed_breed",
    "breed1_freq",
    "Gender",
    "Color1",
    "Color2",
    "Color3",
    "num_colors",
    "MaturitySize",
    "FurLength",
    "Vaccinated",
    "Dewormed",
    "Sterilized",
    "Health",
    "Quantity",
    "is_litter",
    "State",
    "state_freq",
]

MODIFIABLE_FEATURES = [
    "PhotoAmt",
    "has_photo",
    "VideoAmt",
    "has_name",
    "Fee",
    "has_fee",
    "fee_log1p",
    "medical_info_unknown_count",
    "desc_len",
    "desc_word_count",
    "desc_line_count",
    "desc_exclamation_count",
    "desc_digit_count",
    "desc_upper_ratio",
    "desc_has_medical_clarity",
    "desc_has_personality_story",
    "desc_has_adoption_cta",
    "desc_sentiment_proxy",
    "sent_score",
    "sent_magnitude",
    "sent_n_sentences",
    "pawpularity_score",
    "photo_subject_focus_prob",
    "photo_eyes_prob",
    "photo_face_prob",
    "photo_near_prob",
    "photo_action_prob",
    "photo_accessory_prob",
    "photo_group_prob",
    "photo_collage_prob",
    "photo_human_prob",
    "photo_occlusion_prob",
    "photo_info_prob",
    "photo_blur_prob",
    "photo_cv_sharpness",
    "photo_cv_brightness",
    "photo_cv_contrast",
    "photo_cv_saturation",
    "photo_cv_aspect_ratio",
    "photo_cv_edge_density",
]

# Itemized Malaysian RM Care Milestones — transparent shelter cost breakdown ONLY
# (Zero fabricated clinical risk-reduction percentages — P0-6)
STANDARD_MILESTONES = [
    {
        "id": "deworming",
        "label": "Deworming & Flea Care",
        "label_bm": "Rawatan Cacing & Kutu",
        "amount_rm": 25.0,
        "care_scope": "Itemized preventive vet care",
        "description": "Covers broad-spectrum deworming and parasite treatment with shelter vet receipt.",
    },
    {
        "id": "vaccination",
        "label": "Core Vaccination",
        "label_bm": "Vaksinasi Asas",
        "amount_rm": 80.0,
        "care_scope": "Itemized clinic vaccination",
        "description": "Covers DHPPiL / FVRCP core vaccination and confirmed shelter health record.",
    },
    {
        "id": "spay_neuter",
        "label": "Spay / Neuter Surgery",
        "label_bm": "Pembedahan Pemandulan",
        "amount_rm": 150.0,
        "care_scope": "Subsidized shelter surgery",
        "description": "Covers subsidized NGO shelter sterilization procedure and post-op recovery care.",
    },
    {
        "id": "boarding_30d",
        "label": "30-Day Shelter Boarding & Food",
        "label_bm": "Makanan & Penjagaan 30 Hari",
        "amount_rm": 180.0,
        "care_scope": "Monthly food & safe kennel care",
        "description": "Covers 30 days of nutritious meals, clean kennel/cattery care, and shelter upkeep.",
    },
]

# Canonical AdoptionSpeed class -> expected stay days midpoint (matches src/ml/config.py & manifest.json)
SPEED_CLASS_DAYS: dict[int, float] = {
    0: 1.0,
    1: 5.0,
    2: 18.0,
    3: 60.0,
    4: 150.0,
}

DEFAULT_CARE_COST_FORMULAS: dict[str, Any] = {
    "dog_base_by_size": {"1": 150.0, "2": 190.0, "3": 240.0, "4": 290.0},
    "cat_base_by_size": {"1": 110.0, "2": 125.0, "3": 140.0, "4": 155.0},
    "default_size": 2,
    "health_surcharge": {"1": 0.0, "2": 120.0, "3": 320.0},
    "preventive_monthly_amortized": {
        "unvaccinated_or_unknown": 25.0,
        "undewormed_or_unknown": 10.0,
        "unsterilized_or_unknown": 35.0,
    },
    "quantity_sublinear_factor": 0.55,
    "quantity_cap": 8,
}


def estimate_monthly_care_rm(
    pet_type: int,
    maturity_size: int = 2,
    health: int = 1,
    quantity: int = 1,
    vaccinated: int = 3,
    dewormed: int = 3,
    sterilized: int = 3,
    base_multiplier: float = 1.0,
    formulas: dict[str, Any] | None = None,
) -> float:
    """Canonical Malaysian RM monthly shelter care-cost baseline (100% parity with manifest.json & src/ml/config.py)."""
    cfg = formulas or DEFAULT_CARE_COST_FORMULAS
    is_dog = int(pet_type) == 1
    default_size = int(cfg.get("default_size", 2))
    size = int(maturity_size) if int(maturity_size) in (1, 2, 3, 4) else default_size

    base_map = cfg.get("dog_base_by_size" if is_dog else "cat_base_by_size") or (
        DEFAULT_CARE_COST_FORMULAS["dog_base_by_size" if is_dog else "cat_base_by_size"]
    )
    monthly = float(base_map.get(str(size), base_map.get(size, 190.0 if is_dog else 125.0)))

    health_map = cfg.get("health_surcharge") or DEFAULT_CARE_COST_FORMULAS["health_surcharge"]
    h = int(health)
    if str(h) in health_map:
        monthly += float(health_map[str(h)])
    elif h in health_map:
        monthly += float(health_map[h])

    prev = cfg.get("preventive_monthly_amortized") if isinstance(cfg.get("preventive_monthly_amortized"), dict) else {}
    unvacc_rm = float(
        prev.get("unvaccinated_or_unknown", cfg.get("unvaccinated_amortized_rm", 25.0))
    )
    undeworm_rm = float(
        prev.get("undewormed_or_unknown", cfg.get("undewormed_amortized_rm", 10.0))
    )
    unsteril_rm = float(
        prev.get("unsterilized_or_unknown", cfg.get("unsterilized_amortized_rm", 35.0))
    )

    if int(vaccinated) != 1:
        monthly += unvacc_rm
    if int(dewormed) != 1:
        monthly += undeworm_rm
    if int(sterilized) != 1:
        monthly += unsteril_rm

    qty_cap = int(cfg.get("quantity_cap", cfg.get("litter_qty_cap", 8)))
    litter_step = float(cfg.get("quantity_sublinear_factor", cfg.get("litter_step", 0.55)))
    qty = max(1, min(int(quantity), qty_cap))
    scale = 1.0 + litter_step * (qty - 1)
    return round(monthly * scale * float(base_multiplier), 2)


def expected_stay_days_for_class(speed_class: int, business_formulas: dict[str, Any] | None = None) -> float:
    """Return canonical expected stay days midpoint matching src/ml/config.py / manifest.json."""
    mapping = (business_formulas or {}).get("speed_class_expected_days")
    if isinstance(mapping, dict):
        if str(speed_class) in mapping:
            return float(mapping[str(speed_class)])
        if speed_class in mapping:
            return float(mapping[speed_class])
    return float(SPEED_CLASS_DAYS.get(int(speed_class), 60.0))


SIMPSONS_PARADOX_NOTE = (
    "Stage-1 EDA on 14,993 PetFinder.my listings revealed an Age-Sterilization Simpson's Paradox: "
    "older pets are far more likely to already be sterilized AND also face higher baseline long-stay risk, "
    "making naive observational models falsely suggest that sterilization increases risk. FurFund Studio "
    "therefore locks all 23 immutable biological/clinical traits during counterfactual simulation and only "
    "perturbs explicitly selected modifiable listing & visual levers."
)

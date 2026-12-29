"""Configuration and domain constants for FurFund Studio."""

from __future__ import annotations

import os
from pathlib import Path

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

MAX_UPLOAD_BYTES = 8 * 1024 * 1024  # 8 MB hard limit per DESIGN.md & MODEL_CONTRACT.md
ALLOWED_IMAGE_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
}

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
    "Breed1",
    "Breed2",
    "is_mixed_breed",
    "Gender",
    "Color1",
    "Color2",
    "Color3",
    "MaturitySize",
    "FurLength",
    "Health",
    "Quantity",
    "State",
    "Sterilized",
    "Vaccinated",
    "Dewormed",
]

MODIFIABLE_FEATURES = [
    "PhotoAmt",
    "pawpularity_score",
    "photo_blur_prob",
    "photo_occlusion_prob",
    "photo_eyes_prob",
    "photo_face_prob",
    "photo_near_prob",
    "photo_cv_sharpness",
    "photo_cv_brightness",
    "desc_len",
    "desc_word_count",
    "desc_has_medical_clarity",
    "desc_has_personality_story",
    "desc_has_adoption_cta",
    "medical_info_unknown_count",
    "Fee",
]

# Itemized Malaysian RM Care Milestones for Micro-Sponsorship
STANDARD_MILESTONES = [
    {
        "id": "deworming",
        "label": "Deworming & Flea Care",
        "label_bm": "Rawatan Cacing & Kutu",
        "amount_rm": 25.0,
        "description": "Broad-spectrum deworming and parasite treatment with shelter vet record.",
        "risk_reduction_pct": 3.5,
    },
    {
        "id": "vaccination",
        "label": "Core Vaccination",
        "label_bm": "Vaksinasi Asas",
        "amount_rm": 80.0,
        "description": "DHPPiL / FVRCP core vaccination + digital health card for listing clarity.",
        "risk_reduction_pct": 8.0,
    },
    {
        "id": "spay_neuter",
        "label": "Spay / Neuter Surgery",
        "label_bm": "Pembedahan Pemandulan",
        "amount_rm": 150.0,
        "description": "Subsidized shelter sterilization procedure to unlock ready-to-adopt status.",
        "risk_reduction_pct": 11.5,
    },
    {
        "id": "boarding_30d",
        "label": "30-Day Shelter Boarding & Food",
        "label_bm": "Makanan & Penjagaan 30 Hari",
        "amount_rm": 180.0,
        "description": "Safe shelter kennel/cattery care, nutritious meals, and photo-shoot session.",
        "risk_reduction_pct": 14.0,
    },
]

# Transparent Malaysian Shelter Monthly Care Cost Baseline (RM / month)
# Grounded in Malaysian NGO shelter norms (SPCA / PAWS / independent foster costs)
def estimate_monthly_care_rm(
    pet_type: int,
    maturity_size: int = 2,
    health: int = 1,
    quantity: int = 1,
    base_multiplier: float = 1.0,
) -> float:
    """Compute transparent monthly RM care cost baseline for a shelter pet."""
    base = 180.0 if int(pet_type) == 1 else 135.0  # Dog vs Cat baseline
    size_add = {1: 0.0, 2: 20.0, 3: 55.0, 4: 90.0}.get(int(maturity_size), 20.0)
    health_add = {1: 0.0, 2: 110.0, 3: 240.0}.get(int(health), 0.0)
    qty = max(1, min(int(quantity), 10))
    litter_factor = 1.0 + 0.55 * (qty - 1)
    return round((base + size_add + health_add) * litter_factor * base_multiplier, 2)


# Expected stay days mapping by AdoptionSpeed class (PetFinder.my definitions)
SPEED_CLASS_DAYS = {
    0: 1.0,    # Same day
    1: 4.5,    # 1-7 days
    2: 18.0,   # 8-30 days
    3: 60.0,   # 31-90 days
    4: 135.0,  # >100 days (Long-stay / No adoption after 100 days)
}

SIMPSONS_PARADOX_NOTE = (
    "Stage-1 EDA on 14,993 PetFinder.my listings revealed an Age-Sterilization Simpson's Paradox: "
    "older pets are far more likely to already be sterilized AND also face higher baseline long-stay risk, "
    "making naive observational models falsely suggest that sterilization increases risk. FurFund Studio "
    "therefore locks all immutable biological/clinical traits during counterfactual simulation and only "
    "optimizes modifiable listing & visual levers (photo count, photo clarity, bilingual story/CTA, "
    "resolving 'Not Sure' medical fields, and transparent fee framing)."
)

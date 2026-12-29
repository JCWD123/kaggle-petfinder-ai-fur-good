"""Shared paths, schemas, feature groups, and domain constants for FurFund Studio ML."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EVAL_DIR = REPO_ROOT / "eval"
FROZEN_RESCUER_FOLDS = EVAL_DIR / "frozen_rescuer_folds.csv"
FROZEN_PAWPULARITY_FOLDS = EVAL_DIR / "frozen_pawpularity_folds.csv"

DEFAULT_DATA_DIR = Path(os.environ.get("PETFINDER_DATA_DIR", r"D:\kaggle-data\petfinder-ai-fur-good"))
ADOPTION_DATA_DIR = DEFAULT_DATA_DIR / "petfinder-adoption-prediction"
PAWPULARITY_DATA_DIR = DEFAULT_DATA_DIR / "petfinder-pawpularity-score"

# Shared release artifact directory per MODEL_CONTRACT.md & task boundary
DEFAULT_RELEASE_DIR = Path(
    os.environ.get("FURFUND_ARTIFACTS_DIR", r"D:\kaggle-petfinder-ai-fur-good\artifacts\release")
)
WORK_DIR = REPO_ROOT / ".local" / "ml_work"

VISION_BACKBONE_REPO = "WinKawaks/vit-tiny-patch16-224"
VISION_EMBED_DIM = 64
VISION_IMAGE_SIZE = 224

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

PAWPULARITY_DIAG_COLS = [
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

DIAG_FEATURE_NAMES = [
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
]

OPENCV_FEATURE_NAMES = [
    "photo_cv_sharpness",
    "photo_cv_brightness",
    "photo_cv_contrast",
    "photo_cv_saturation",
    "photo_cv_aspect_ratio",
    "photo_cv_edge_density",
]

# Strict Immutable vs Modifiable split (MODEL_CONTRACT.md §4 — Anti-Simpson's-Paradox Guard)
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

TEXT_SVD_DIM = 24
TEXT_SVD_FEATURES = [f"text_svd_{i}" for i in range(TEXT_SVD_DIM)]

MODIFIABLE_LISTING_FEATURES = [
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
]

MODIFIABLE_VISION_FEATURES = (
    ["pawpularity_score"] + DIAG_FEATURE_NAMES + OPENCV_FEATURE_NAMES
)

MODIFIABLE_FEATURES = MODIFIABLE_LISTING_FEATURES + MODIFIABLE_VISION_FEATURES + TEXT_SVD_FEATURES
ALL_FEATURES = IMMUTABLE_FEATURES + MODIFIABLE_FEATURES

# Empirical & domain-validated LightGBM monotone constraints for P(AdoptionSpeed == 4)
# -1 = higher value reduces long-stay risk; +1 = higher value increases long-stay risk; 0 = unconstrained
MONOTONE_CONSTRAINTS_MAP: dict[str, int] = {
    "PhotoAmt": -1,
    "has_photo": -1,
    "has_name": -1,
    "medical_info_unknown_count": 1,
    "desc_len": -1,
    "desc_word_count": -1,
    "desc_has_medical_clarity": -1,
    "desc_has_personality_story": -1,
    "desc_has_adoption_cta": -1,
    "pawpularity_score": -1,
    "photo_eyes_prob": -1,
    "photo_face_prob": -1,
    "photo_blur_prob": 1,
    "photo_occlusion_prob": 1,
    "photo_cv_sharpness": -1,
}

FEATURE_LABELS: dict[str, str] = {
    "Type": "Species (Dog / Cat)",
    "Age": "Pet Age (months)",
    "age_log1p": "Pet Age (log scale)",
    "age_bucket": "Life Stage",
    "Breed1": "Primary Breed",
    "Breed2": "Secondary Breed",
    "is_mixed_breed": "Mixed-Breed Heritage",
    "breed1_freq": "Breed Popularity in Malaysia",
    "Gender": "Gender",
    "Color1": "Primary Coat Color",
    "Color2": "Secondary Coat Color",
    "Color3": "Tertiary Coat Color",
    "num_colors": "Coat Color Pattern Count",
    "MaturitySize": "Expected Adult Size",
    "FurLength": "Coat Length",
    "Vaccinated": "Vaccination Record",
    "Dewormed": "Deworming Record",
    "Sterilized": "Spay/Neuter Record",
    "Health": "Health Condition",
    "Quantity": "Litter / Group Size",
    "is_litter": "Multi-Pet Litter",
    "State": "Malaysian State",
    "state_freq": "Regional Adopter Pool",
    "PhotoAmt": "Number of Listing Photos",
    "has_photo": "Has Primary Photo",
    "VideoAmt": "Listing Videos",
    "has_name": "Pet Given a Name",
    "Fee": "Adoption Fee (RM)",
    "has_fee": "Has Adoption Fee",
    "fee_log1p": "Adoption Fee (log RM)",
    "medical_info_unknown_count": "Unconfirmed Medical Fields",
    "desc_len": "Story Length (Characters)",
    "desc_word_count": "Story Length (Words)",
    "desc_line_count": "Story Paragraph Structure",
    "desc_exclamation_count": "Story Warmth & Enthusiasm",
    "desc_digit_count": "Specific Age/Contact Details",
    "desc_upper_ratio": "ALL-CAPS Ratio",
    "desc_has_medical_clarity": "Clear Vet/Health Notes in Story",
    "desc_has_personality_story": "Personality & Temperament Story",
    "desc_has_adoption_cta": "Clear Contact / Adoption CTA",
    "desc_sentiment_proxy": "Bilingual Story Tone",
    "sent_score": "Description Sentiment Polarity",
    "sent_magnitude": "Description Expressiveness",
    "sent_n_sentences": "Story Detail Depth (Sentences)",
    "pawpularity_score": "ML Photo Appeal (Pawpularity)",
    "photo_subject_focus_prob": "Photo Subject Focus",
    "photo_eyes_prob": "Clear Eye Contact in Photo",
    "photo_face_prob": "Clear Pet Face Framing",
    "photo_near_prob": "Close-Up Composition",
    "photo_action_prob": "Action / Playful Pose",
    "photo_accessory_prob": "Cute Accessory / Collar",
    "photo_group_prob": "Multiple Animals in Photo",
    "photo_collage_prob": "Photo Collage Clutter",
    "photo_human_prob": "Human Presence in Photo",
    "photo_occlusion_prob": "Cage Bars / Occlusion",
    "photo_info_prob": "Text Overlay on Photo",
    "photo_blur_prob": "Photo Blur / Low Sharpness",
    "photo_cv_sharpness": "Image Sharpness (Laplacian)",
    "photo_cv_brightness": "Photo Lighting Brightness",
    "photo_cv_contrast": "Photo Contrast",
    "photo_cv_saturation": "Photo Color Richness",
    "photo_cv_aspect_ratio": "Photo Framing Aspect Ratio",
    "photo_cv_edge_density": "Background Visual Complexity",
}

for _i in range(TEXT_SVD_DIM):
    FEATURE_LABELS[f"text_svd_{_i}"] = f"Story Semantic Theme #{_i + 1}"

# Canonical versioned business formulas shared identically with pf-webapp via manifest.json
SPEED_CLASS_EXPECTED_DAYS: dict[int, float] = {0: 1.0, 1: 5.0, 2: 18.0, 3: 60.0, 4: 150.0}

CARE_COST_RM_SPEC: dict[str, object] = {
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

BUSINESS_FORMULAS: dict[str, object] = {
    "version": "1.0",
    "speed_class_expected_days": {str(k): int(v) for k, v in SPEED_CLASS_EXPECTED_DAYS.items()},
    "care_cost_rm": CARE_COST_RM_SPEC,
}

VISION_PREPROCESSING_SPEC: dict[str, object] = {
    "version": "1.0",
    "onnx_input_size": VISION_IMAGE_SIZE,
    "onnx_color_order": "RGB",
    "onnx_resize_interpolation": "cv2.INTER_AREA",
    "imagenet_mean": list(IMAGENET_MEAN),
    "imagenet_std": list(IMAGENET_STD),
    "opencv_max_side": 256,
    "opencv_resize_interpolation": "cv2.INTER_AREA",
    "opencv_brightness_channel": "grayscale_mean_div_255",
    "opencv_contrast_channel": "grayscale_std_div_255",
    "opencv_sharpness_formula": "log1p(max(0.0, var(Laplacian(gray, CV_64F))))",
    "opencv_saturation_channel": "hsv_s_mean_div_255",
    "opencv_canny_thresholds": [80, 180],
}


def estimate_monthly_care_rm(
    pet_type: int,
    maturity_size: int,
    health: int,
    quantity: int,
    vaccinated: int,
    dewormed: int,
    sterilized: int,
) -> float:
    """Transparent Malaysian Ringgit (RM) monthly shelter care-cost baseline.

    Uses exact canonical coefficients from CARE_COST_RM_SPEC (exported to manifest.json
    under business_formulas.care_cost_rm so pf-webapp computes identical RM values).
    """
    spec = CARE_COST_RM_SPEC
    is_dog = int(pet_type) == 1
    size_key = str(int(maturity_size)) if int(maturity_size) in (1, 2, 3, 4) else str(spec["default_size"])
    base_table = spec["dog_base_by_size"] if is_dog else spec["cat_base_by_size"]
    monthly = float(base_table[size_key])

    health_table = spec["health_surcharge"]
    monthly += float(health_table.get(str(int(health)), 0.0))

    prev = spec["preventive_monthly_amortized"]
    if int(vaccinated) != 1:
        monthly += float(prev["unvaccinated_or_unknown"])
    if int(dewormed) != 1:
        monthly += float(prev["undewormed_or_unknown"])
    if int(sterilized) != 1:
        monthly += float(prev["unsterilized_or_unknown"])

    qty = max(1, min(int(quantity), int(spec["quantity_cap"])))
    scale = 1.0 + float(spec["quantity_sublinear_factor"]) * (qty - 1)
    return round(monthly * scale, 2)

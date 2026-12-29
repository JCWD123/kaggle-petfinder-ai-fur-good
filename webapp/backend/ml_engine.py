"""Unified ML Inference Engine supporting fail-closed live_ml (LightGBM + ONNX) and honest demo_fallback."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

from .config import (
    IMMUTABLE_FEATURES,
    MODIFIABLE_FEATURES,
    PAWPULARITY_DIAGNOSTICS,
    REQUIRED_MANIFEST_GATES,
    REQUIRED_RELEASE_FILES,
    SIMPSONS_PARADOX_NOTE,
    STANDARD_MILESTONES,
    estimate_monthly_care_rm,
    expected_stay_days_for_class,
)
from .image_utils import (
    auto_enhance_pet_image,
    compute_cv_photo_metrics,
    compute_cv_visual_embedding,
    decode_uploaded_image,
    format_diagnostics_list,
    preprocess_bgr_for_onnx,
    resolve_pet_image_path,
)

try:
    import lightgbm as lgb
except Exception:  # pragma: no cover
    lgb = None

try:
    import onnxruntime as ort
except Exception:  # pragma: no cover
    ort = None


TOKEN_RE = re.compile(r"(?u)\b[a-zA-Z0-9]{2,}\b")

MEDICAL_RE = re.compile(
    r"\b(vaccinat\w*|vaksin\w*|deworm\w*|ubat\s+cacing|spay\w*|neuter\w*|steriliz\w*|"
    r"kasi|mandul|vet\b|veterinar\w*|klinik|healthy|sihat|microchip\w*|deflea\w*|tick|flea|"
    r"blood\s+test|checkup|check-up|parvo|fiv|felv|medicine|ubat)\b",
    re.IGNORECASE,
)
PERSONALITY_RE = re.compile(
    r"\b(friendly|manja|playful|aktif|gentle|baik|sweet|affectionate|cuddl\w*|smart|"
    r"loyal|shy|calm|toilet|litter|house[\s-]*trained|potty|loves?|obedient|cheerful|"
    r"jinak|mesra|caring|curious|quiet|energetic|sociable|good\s+with)\b",
    re.IGNORECASE,
)
CTA_RE = re.compile(
    r"\b(whatsapp|whatssap|wasap|call|sms|pm\b|contact|hubungi|adopt\w*|foster\w*|"
    r"forever\s+home|rumah|selangor|kuala\s+lumpur|\bkl\b|penang|johor|subang|\bpj\b|"
    r"petaling|cheras|ampang|shah\s+alam|klang|puchong|melaka|ipoh|sabah|sarawak|"
    r"message|inbox|email|01[0-9][- ]?[0-9]{3,})\b",
    re.IGNORECASE,
)
POS_WORDS_RE = re.compile(
    r"\b(lovely|cute|comel|sweet|friendly|manja|playful|healthy|sihat|gentle|happy|"
    r"active|aktif|good|baik|adorable|smart|clean|bersih|loving|affectionate|wonderful|"
    r"beautiful|cantik|cheerful|loyal|precious|trained|obedient|safe)\b",
    re.IGNORECASE,
)
NEG_WORDS_RE = re.compile(
    r"\b(injur\w*|cedera|sick|sakit|abandon\w*|buang|dumped|urgent|kecemasan|stray|"
    r"terbiar|abuse\w*|starv\w*|malnourish\w*|blind|buta|limp\w*|wound\w*|luka|tumor|"
    r"cancer|euthan\w*|put\s+down|sad|scared|takut|fearful|trauma\w*|mange|kurap)\b",
    re.IGNORECASE,
)
UNNAMED_RE = re.compile(
    r"^\s*(no\s*name|unnamed|unknown|none|n/?a|nil|puppy|puppies|kitten|kittens|"
    r"dog|cat|male|female|stray|\d+|-|\?)*\s*$",
    re.IGNORECASE,
)

VISION_DIAG_COLS = [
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
DIAG_COL_BY_NAME = dict(zip(PAWPULARITY_DIAGNOSTICS, VISION_DIAG_COLS))
VISION_CV_COLS = [
    "photo_cv_sharpness",
    "photo_cv_brightness",
    "photo_cv_contrast",
    "photo_cv_saturation",
    "photo_cv_aspect_ratio",
    "photo_cv_edge_density",
]
ALL_VISION_COLS = ["pawpularity_score"] + VISION_DIAG_COLS + VISION_CV_COLS

GENDER_NAMES = {1: "Male", 2: "Female", 3: "Mixed / Litter"}
HEALTH_NAMES = {1: "Healthy", 2: "Minor Injury", 3: "Serious Injury"}

FEATURE_LABELS: dict[str, str] = {
    "Type": "Species (Dog vs Cat)",
    "Age": "Pet Age (Months)",
    "age_log1p": "Pet Age (Log Scale)",
    "age_bucket": "Life-Stage Age Bracket",
    "Breed1": "Primary Breed",
    "Breed2": "Secondary Breed",
    "is_mixed_breed": "Mixed-Breed Profile",
    "breed1_freq": "Breed Commonality in Malaysia",
    "Gender": "Gender",
    "Color1": "Primary Coat Color",
    "Color2": "Secondary Coat Color",
    "Color3": "Tertiary Coat Color",
    "num_colors": "Coat Color Count",
    "MaturitySize": "Adult Size",
    "FurLength": "Coat Length",
    "Health": "Clinical Health Condition",
    "Quantity": "Litter / Group Size",
    "is_litter": "Multi-Pet Litter Listing",
    "State": "Malaysian State",
    "state_freq": "State Adopter Density",
    "Sterilized": "Sterilization Status",
    "Vaccinated": "Vaccination Status",
    "Dewormed": "Deworming Status",
    "PhotoAmt": "Number of Photos",
    "has_photo": "Has At Least One Photo",
    "VideoAmt": "Video Clips Attached",
    "has_name": "Has Personal Pet Name",
    "pawpularity_score": "Photo Appeal (Pawpularity)",
    "photo_subject_focus_prob": "Subject Focus Framing",
    "photo_blur_prob": "Photo Blur Risk",
    "photo_occlusion_prob": "Cage / Occlusion Risk",
    "photo_eyes_prob": "Visible Eyes Signal",
    "photo_face_prob": "Clear Face Framing",
    "photo_near_prob": "Close-Up Framing",
    "photo_action_prob": "Playful Action Pose",
    "photo_accessory_prob": "Collar / Bandana Accent",
    "photo_group_prob": "Multi-Animal Photo",
    "photo_collage_prob": "Stitched Collage Penalty",
    "photo_human_prob": "Human Clutter in Frame",
    "photo_info_prob": "Text Overlay in Photo",
    "photo_cv_sharpness": "Image Sharpness (Log Laplacian)",
    "photo_cv_brightness": "Image Daylight Brightness",
    "photo_cv_contrast": "Image RMS Contrast",
    "photo_cv_saturation": "Coat Color Saturation",
    "photo_cv_aspect_ratio": "Photo Aspect Ratio",
    "photo_cv_edge_density": "Background Edge Clutter",
    "desc_len": "Description Length",
    "desc_word_count": "Description Word Count",
    "desc_line_count": "Description Paragraph Lines",
    "desc_exclamation_count": "Description Exclamation Marks",
    "desc_digit_count": "Phone / Detail Digits in Bio",
    "desc_upper_ratio": "Uppercase Ratio in Bio",
    "desc_has_medical_clarity": "Medical Clarity in Caption",
    "desc_has_personality_story": "Personality Story in Caption",
    "desc_has_adoption_cta": "Clear Contact / Adoption CTA",
    "desc_sentiment_proxy": "Bilingual Warmth Sentiment",
    "sent_score": "Description Sentiment Polarity",
    "sent_magnitude": "Story Emotional Depth",
    "sent_n_sentences": "Description Sentence Count",
    "medical_info_unknown_count": "Unverified 'Not Sure' Medical Fields",
    "Fee": "Adoption Fee Framing (RM)",
    "has_fee": "Adoption Fee Specified",
    "fee_log1p": "Adoption Fee (Log RM)",
}


def _format_feature_label(feature_name: str) -> str:
    if feature_name in FEATURE_LABELS:
        return FEATURE_LABELS[feature_name]
    if feature_name.startswith("text_svd_"):
        suffix = feature_name.split("text_svd_", 1)[1]
        if suffix.isdigit():
            return f"Description Narrative Topic #{int(suffix) + 1}"
    return feature_name.replace("_", " ").title()


def _is_nan(v: Any) -> bool:
    if v is None:
        return True
    try:
        return math.isnan(float(v))
    except (TypeError, ValueError):
        return True


def _opt_float(v: Any) -> float | None:
    if _is_nan(v):
        return None
    return float(v)


def _has_valid_name(name: Any) -> float:
    if name is None or (isinstance(name, float) and math.isnan(name)):
        return 0.0
    s = str(name).strip()
    if len(s) < 2 or UNNAMED_RE.match(s):
        return 0.0
    return 1.0


def _age_to_bucket(age_months: float) -> float:
    a = float(age_months)
    if a <= 3.0:
        return 0.0
    if a <= 6.0:
        return 1.0
    if a <= 12.0:
        return 2.0
    if a <= 36.0:
        return 3.0
    return 4.0


def _sigmoid(x: float) -> float:
    x = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def _urgency_tier(prob: float) -> str:
    if prob >= 0.45:
        return "urgent"
    if prob >= 0.25:
        return "watch"
    return "healthy"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 256), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_text_signals(description: str) -> dict[str, float]:
    s_strip = (description or "").strip()
    length = len(s_strip)
    words = s_strip.split() if s_strip else []
    n_words = len(words)
    n_lines = s_strip.count("\n") + (1 if length > 0 else 0)
    n_excl = s_strip.count("!")
    n_digits = sum(ch.isdigit() for ch in s_strip)
    n_alpha = sum(ch.isalpha() for ch in s_strip)
    n_upper = sum(ch.isupper() for ch in s_strip)
    upper_ratio = float(n_upper) / float(max(1, n_alpha))

    n_pos = len(POS_WORDS_RE.findall(s_strip))
    n_neg = len(NEG_WORDS_RE.findall(s_strip))
    sent_proxy = float(n_pos - n_neg) / float(n_pos + n_neg + 2)

    return {
        "desc_len": float(length),
        "desc_word_count": float(n_words),
        "desc_line_count": float(n_lines),
        "desc_exclamation_count": float(n_excl),
        "desc_digit_count": float(n_digits),
        "desc_upper_ratio": round(upper_ratio, 5),
        "desc_has_medical_clarity": 1.0 if MEDICAL_RE.search(s_strip) else 0.0,
        "desc_has_personality_story": 1.0 if PERSONALITY_RE.search(s_strip) else 0.0,
        "desc_has_adoption_cta": 1.0 if CTA_RE.search(s_strip) else 0.0,
        "desc_sentiment_proxy": round(sent_proxy, 5),
    }


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return round(total / (1024.0 * 1024.0), 2)


class FurFundMLEngine:
    """Loads fail-closed verified production ML artifacts when valid, or honest demo_fallback."""

    def __init__(self, artifacts_dir: Path, data_dir: Path) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.data_dir = Path(data_dir)
        self.start_time = time.monotonic()

        self.mode: str = "demo_fallback"
        self.model_loaded: bool = False
        self.all_gates_pass: bool | None = None
        self.live_ml_failure_reason: str | None = None
        self.manifest: dict[str, Any] = {}
        self.business_formulas: dict[str, Any] = {}
        self.bundle_mb: float = 0.0

        # Live ML objects
        self.lgb_long_stay: Any = None
        self.lgb_speed: Any = None
        self.calibrator: dict[str, Any] = {}
        self.text_pipeline: dict[str, Any] = {}
        self._tp_vocab: dict[str, int] = {}
        self._tp_idf: np.ndarray = np.zeros(0, dtype=np.float32)
        self._tp_svd_components: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._tp_breed1_freq: dict[str, float] = {}
        self._tp_state_freq: dict[str, float] = {}
        self._tp_vision_medians: dict[str, float] = {}
        self._tp_sent_surrogate: dict[str, Any] = {}
        self.vision_session: Any = None
        self.vision_input_name: str = "pixel_values"
        self.vision_output_names: list[str] = []
        self.feature_names: list[str] = []
        self.immutable_features: set[str] = set(IMMUTABLE_FEATURES)
        self.modifiable_features: set[str] = set(MODIFIABLE_FEATURES)

        # Twin index
        self.twin_embeddings: np.ndarray | None = None
        self.twin_pet_ids: list[str] = []

        # Catalog dataframe & lookup maps
        self.catalog_df: pd.DataFrame = pd.DataFrame()
        self.pet_lookup: dict[str, dict[str, Any]] = {}
        self.breed_map: dict[int, str] = {}
        self.state_map: dict[int, str] = {}
        self.color_map: dict[int, str] = {}
        self.featured_pet_ids: list[str] = []

        # Strictly measured real wall-clock latency ring buffers (no hardcoded defaults!)
        self.pet_latencies_ms: deque[float] = deque(maxlen=500)
        self.photo_latencies_ms: deque[float] = deque(maxlen=500)
        self._rescuers_cache: list[dict[str, Any]] | None = None

        self._load_label_maps()
        if not self._try_load_live_ml():
            self._load_demo_fallback_catalog()

    def _load_label_maps(self) -> None:
        base = self.data_dir / "petfinder-adoption-prediction"
        breed_csv = base / "breed_labels.csv"
        state_csv = base / "state_labels.csv"
        color_csv = base / "color_labels.csv"

        if breed_csv.exists():
            bdf = pd.read_csv(breed_csv)
            self.breed_map = {int(r["BreedID"]): str(r["BreedName"]) for _, r in bdf.iterrows()}
        else:
            self.breed_map = {307: "Mixed Breed", 266: "Domestic Short Hair", 265: "Domestic Medium Hair"}

        if state_csv.exists():
            sdf = pd.read_csv(state_csv)
            self.state_map = {int(r["StateID"]): str(r["StateName"]) for _, r in sdf.iterrows()}
        else:
            self.state_map = {
                41326: "Selangor",
                41401: "Kuala Lumpur",
                41327: "Pulau Pinang",
                41336: "Johor",
                41330: "Perak",
                41324: "Melaka",
            }

        if color_csv.exists():
            cdf = pd.read_csv(color_csv)
            self.color_map = {int(r["ColorID"]): str(r["ColorName"]) for _, r in cdf.iterrows()}
        else:
            self.color_map = {1: "Black", 2: "Brown", 3: "Golden", 4: "Yellow", 5: "Cream", 6: "Gray", 7: "White"}

    def _fail_live_ml(self, reason: str, preserve_manifest: bool = True) -> bool:
        """Fail-closed reset when any artifact, digest, feature order, or gate check fails."""
        self.lgb_long_stay = None
        self.lgb_speed = None
        self.vision_session = None
        self.calibrator = {}
        self.text_pipeline = {}
        self._tp_vocab = {}
        self._tp_idf = np.zeros(0, dtype=np.float32)
        self._tp_svd_components = np.zeros((0, 0), dtype=np.float32)
        self._tp_breed1_freq = {}
        self._tp_state_freq = {}
        self._tp_vision_medians = {}
        self._tp_sent_surrogate = {}
        self.twin_embeddings = None
        self.twin_pet_ids = []
        self.mode = "demo_fallback"
        self.model_loaded = False
        self.all_gates_pass = False
        self.live_ml_failure_reason = reason
        if not preserve_manifest:
            self.manifest = {}
        return False

    def _try_load_live_ml(self) -> bool:
        """Strict fail-closed release bundle loader verifying all 7 files, SHA256s, feature order, and gates (P0-3)."""
        manifest_path = self.artifacts_dir / "manifest.json"
        if not manifest_path.exists():
            self.all_gates_pass = None
            self.live_ml_failure_reason = "manifest.json not found in FURFUND_ARTIFACTS_DIR"
            return False
        if lgb is None or ort is None:
            return self._fail_live_ml("lightgbm or onnxruntime not installed", preserve_manifest=False)

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return self._fail_live_ml(f"Invalid manifest.json: {exc}", preserve_manifest=False)

        self.manifest = manifest
        self.business_formulas = manifest.get("business_formulas") or {}

        # 1) Require ALL 7 release files to exist on disk
        missing_files = [fn for fn in REQUIRED_RELEASE_FILES if not (self.artifacts_dir / fn).is_file()]
        if missing_files:
            return self._fail_live_ml(f"Incomplete release bundle; missing files: {', '.join(missing_files)}")

        # 2) Verify SHA256 digest of EVERY required file against manifest.json["files"]
        manifest_files = manifest.get("files")
        if not isinstance(manifest_files, dict):
            return self._fail_live_ml("manifest.json missing required 'files' SHA256 digest table")

        for fname in REQUIRED_RELEASE_FILES:
            meta = manifest_files.get(fname)
            expected_sha = meta.get("sha256") if isinstance(meta, dict) else None
            if not isinstance(expected_sha, str) or len(expected_sha.strip()) != 64:
                return self._fail_live_ml(f"manifest.json missing valid SHA256 digest for {fname}")
            actual_sha = _sha256_file(self.artifacts_dir / fname)
            if actual_sha.lower() != expected_sha.strip().lower():
                return self._fail_live_ml(
                    f"SHA256 mismatch for {fname}: expected {expected_sha[:12]}..., got {actual_sha[:12]}..."
                )

        # 3) Verify EVERY independent gate in manifest.json["gates"] explicitly equals boolean True
        gates = manifest.get("gates")
        if not isinstance(gates, dict):
            return self._fail_live_ml("manifest.json missing explicit 'gates' verification object")
        failed_gates = [g for g in REQUIRED_MANIFEST_GATES if gates.get(g) is not True]
        if failed_gates:
            return self._fail_live_ml(f"Release gate verification failed or missing: {', '.join(failed_gates)}")

        try:
            # 4) Load all 7 artifacts strictly
            self.lgb_long_stay = lgb.Booster(model_file=str(self.artifacts_dir / "lgbm_long_stay.txt"))
            self.lgb_speed = lgb.Booster(model_file=str(self.artifacts_dir / "lgbm_adoption_speed.txt"))
            self.calibrator = json.loads(
                (self.artifacts_dir / "lgbm_long_stay_calibrator.json").read_text(encoding="utf-8")
            )
            if not isinstance(self.calibrator, dict) or not (
                ("coef" in self.calibrator and "intercept" in self.calibrator)
                or ("x_thresholds" in self.calibrator and "y_values" in self.calibrator)
            ):
                return self._fail_live_ml("Invalid lgbm_long_stay_calibrator.json schema")

            # Verify exact ordered feature_names match BOTH LightGBM boosters
            manifest_feats = manifest.get("feature_names")
            if not isinstance(manifest_feats, list) or not manifest_feats:
                return self._fail_live_ml("manifest.json missing ordered 'feature_names'")
            if list(manifest_feats) != list(self.lgb_long_stay.feature_name()):
                return self._fail_live_ml("Feature order mismatch between manifest.json and lgbm_long_stay.txt")
            if list(manifest_feats) != list(self.lgb_speed.feature_name()):
                return self._fail_live_ml("Feature order mismatch between manifest.json and lgbm_adoption_speed.txt")

            self.feature_names = list(manifest_feats)
            if manifest.get("immutable_features"):
                self.immutable_features = set(manifest["immutable_features"])
            if manifest.get("modifiable_features"):
                self.modifiable_features = set(manifest["modifiable_features"])

            # Load text_pipeline.json
            self.text_pipeline = json.loads(
                (self.artifacts_dir / "text_pipeline.json").read_text(encoding="utf-8")
            )
            self._tp_vocab = {str(k): int(v) for k, v in (self.text_pipeline.get("vocab") or {}).items()}
            self._tp_idf = np.asarray(self.text_pipeline.get("idf") or [], dtype=np.float32)
            raw_comps = self.text_pipeline.get("svd_components")
            if raw_comps is None:
                raw_comps = self.text_pipeline.get("components")
            self._tp_svd_components = (
                np.asarray(raw_comps, dtype=np.float32) if raw_comps is not None else np.zeros((0, 0), dtype=np.float32)
            )
            self._tp_breed1_freq = {
                str(k): float(v) for k, v in (self.text_pipeline.get("breed1_freq") or {}).items()
            }
            self._tp_state_freq = {
                str(k): float(v) for k, v in (self.text_pipeline.get("state_freq") or {}).items()
            }
            self._tp_vision_medians = {
                str(k): float(v) for k, v in (self.text_pipeline.get("vision_medians") or {}).items()
            }
            raw_sur = self.text_pipeline.get("sent_surrogate") or {}
            if raw_sur and "score_coef" in raw_sur:
                self._tp_sent_surrogate = {
                    "score_coef": np.asarray(raw_sur["score_coef"], dtype=np.float32),
                    "score_intercept": float(raw_sur.get("score_intercept", 0.0)),
                    "mag_coef": np.asarray(raw_sur["mag_coef"], dtype=np.float32),
                    "mag_intercept": float(raw_sur.get("mag_intercept", 0.0)),
                    "nsent_coef": np.asarray(raw_sur["nsent_coef"], dtype=np.float32),
                    "nsent_intercept": float(raw_sur.get("nsent_intercept", 0.0)),
                }

            # Load ONNX vision model with 4 threads + ORT_ENABLE_ALL
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 4
            sess_opts.inter_op_num_threads = 1
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.vision_session = ort.InferenceSession(
                str(self.artifacts_dir / "pawpularity_vision.onnx"),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            self.vision_input_name = self.vision_session.get_inputs()[0].name
            self.vision_output_names = [o.name for o in self.vision_session.get_outputs()]

            # Load twin_index.npz strictly
            z = np.load(self.artifacts_dir / "twin_index.npz", allow_pickle=False)
            if "embeddings" not in z or "pet_ids" not in z:
                return self._fail_live_ml("twin_index.npz missing 'embeddings' or 'pet_ids'")
            emb = z["embeddings"].astype(np.float32)
            pids = [str(x) for x in z["pet_ids"].tolist()]
            if emb.ndim != 2 or len(pids) == 0 or emb.shape[0] != len(pids):
                return self._fail_live_ml("twin_index.npz has empty or mismatched embeddings/pet_ids")
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            self.twin_embeddings = emb / np.clip(norms, 1e-8, None)
            self.twin_pet_ids = pids

            # Load shelter_catalog.parquet
            df = pd.read_parquet(self.artifacts_dir / "shelter_catalog.parquet")
            if df.empty:
                return self._fail_live_ml("shelter_catalog.parquet is empty")
            self._normalize_catalog(df)

            # Silent warmup passes (NOT recorded in latency telemetry)
            self.vision_session.run(
                None,
                {self.vision_input_name: np.zeros((1, 3, 224, 224), dtype=np.float32)},
            )
            compute_cv_photo_metrics(np.zeros((64, 64, 3), dtype=np.uint8))
            dummy_tab = np.zeros((1, len(self.feature_names)), dtype=np.float32)
            self.lgb_long_stay.predict(dummy_tab, raw_score=True, num_threads=1)
            self.lgb_long_stay.predict(dummy_tab, pred_contrib=True, num_threads=1)
            self.lgb_speed.predict(dummy_tab, num_threads=1)

            self.bundle_mb = _dir_size_mb(self.artifacts_dir)
            self.mode = "live_ml"
            self.model_loaded = True
            self.all_gates_pass = True
            self.live_ml_failure_reason = None
            return True
        except Exception as exc:
            return self._fail_live_ml(f"Failed loading release bundle: {exc}")

    def _load_demo_fallback_catalog(self) -> None:
        """Load real PetFinder.my train.csv rows (or synthetic mini-catalog if data_dir missing)."""
        train_csv = self.data_dir / "petfinder-adoption-prediction" / "train" / "train.csv"
        if train_csv.exists():
            df = pd.read_csv(train_csv)
        else:
            df = self._make_minimal_synthetic_catalog()

        df["Name"] = df["Name"].fillna("").astype(str).str.strip()
        df.loc[df["Name"] == "", "Name"] = "Unnamed Rescue"
        df["Description"] = df["Description"].fillna("").astype(str)
        df["TypeName"] = np.where(df["Type"].astype(int) == 1, "Dog", "Cat")
        df["BreedName"] = df["Breed1"].astype(int).map(self.breed_map).fillna("Mixed Breed")
        df["ColorName"] = df["Color1"].astype(int).map(self.color_map).fillna("Mixed Coat")
        df["StateName"] = df["State"].astype(int).map(self.state_map).fillna("Selangor")
        df["PhotoAmt"] = df["PhotoAmt"].fillna(0).astype(float).round().astype(int)
        df["VideoAmt"] = df["VideoAmt"].fillna(0).astype(int) if "VideoAmt" in df.columns else 0
        df["Age"] = df["Age"].fillna(12).astype(int)
        df["Fee"] = df["Fee"].fillna(0).astype(float)
        df["Quantity"] = df["Quantity"].fillna(1).astype(int)
        df["Health"] = df["Health"].fillna(1).astype(int)
        df["MaturitySize"] = df["MaturitySize"].fillna(2).astype(int)

        photo_amt = df["PhotoAmt"].to_numpy(dtype=np.float32)
        age = df["Age"].to_numpy(dtype=np.float32)
        is_dog = (df["Type"].to_numpy() == 1).astype(np.float32)
        is_mixed = ((df["Breed1"].to_numpy() == 307) | (df["Breed2"].to_numpy() > 0)).astype(np.float32)
        injured = (df["Health"].to_numpy() >= 2).astype(np.float32)
        litter = (df["Quantity"].to_numpy() >= 2).astype(np.float32)
        desc_len = df["Description"].str.len().to_numpy(dtype=np.float32)
        unk_med = (
            (df["Vaccinated"].to_numpy() == 3).astype(np.float32)
            + (df["Dewormed"].to_numpy() == 3).astype(np.float32)
            + (df["Sterilized"].to_numpy() == 3).astype(np.float32)
        )
        fee = df["Fee"].to_numpy(dtype=np.float32)
        outer_state = (~df["State"].isin([41326, 41401])).to_numpy(dtype=np.float32)

        logit = (
            -0.95
            + np.where(photo_amt == 0, 1.38, np.where(photo_amt <= 2, 0.35, np.where(photo_amt >= 6, -0.52, -0.10)))
            + np.where(age >= 36, 0.65, np.where(age >= 7, 0.42, np.where(age <= 3, -0.45, 0.0)))
            + 0.24 * is_dog * is_mixed
            + 0.48 * injured
            + 0.28 * litter
            + 0.22 * outer_state
            + np.where(desc_len < 60, 0.34, np.where(desc_len > 260, -0.22, 0.0))
            + 0.16 * unk_med
            + np.where(fee > 150, 0.18, 0.0)
        )
        probs = 1.0 / (1.0 + np.exp(-np.clip(logit, -10.0, 10.0)))
        df["prob_long_stay"] = np.round(probs.astype(np.float64), 4)
        pred_cls = np.where(
            probs >= 0.48, 4, np.where(probs >= 0.32, 3, np.where(probs >= 0.20, 2, np.where(probs >= 0.12, 1, 0)))
        )
        df["pred_speed_class"] = pred_cls
        df["expected_stay_days"] = [expected_stay_days_for_class(int(c)) for c in pred_cls]

        df["est_monthly_care_rm"] = [
            estimate_monthly_care_rm(int(t), int(ms), int(h), int(q), int(v), int(d), int(s))
            for t, ms, h, q, v, d, s in zip(
                df["Type"], df["MaturitySize"], df["Health"], df["Quantity"],
                df["Vaccinated"], df["Dewormed"], df["Sterilized"],
            )
        ]
        df["funding_priority_score"] = np.round(df["prob_long_stay"] * df["est_monthly_care_rm"], 2)

        hash_jitter = (df["PetID"].astype(str).apply(lambda s: (sum(ord(c) for c in s) % 19) - 9)).to_numpy(dtype=np.float32)
        paw_proxy = np.clip(38.0 + np.minimum(photo_amt, 6) * 2.8 - 4.0 * injured + hash_jitter, 16.0, 82.0)
        df["pawpularity_score"] = np.where(photo_amt > 0, np.round(paw_proxy, 1), np.nan)
        df["photo_blur_prob"] = np.where(photo_amt > 0, np.round(np.clip(0.24 - 0.02 * photo_amt, 0.05, 0.6), 3), np.nan)
        df["photo_occlusion_prob"] = np.where(photo_amt > 0, 0.22, np.nan)
        df["photo_eyes_prob"] = np.where(photo_amt > 0, 0.66, np.nan)
        df["photo_face_prob"] = np.where(photo_amt > 0, 0.74, np.nan)
        df["photo_near_prob"] = np.where(photo_amt > 0, 0.58, np.nan)
        df["photo_cv_sharpness"] = np.where(photo_amt > 0, 5.2, np.nan)
        df["photo_cv_brightness"] = np.where(photo_amt > 0, 0.47, np.nan)
        df["photo_cv_contrast"] = np.where(photo_amt > 0, 0.22, np.nan)
        df["photo_cv_saturation"] = np.where(photo_amt > 0, 0.23, np.nan)
        df["photo_cv_aspect_ratio"] = np.where(photo_amt > 0, 1.0, np.nan)
        df["photo_cv_edge_density"] = np.where(photo_amt > 0, 0.10, np.nan)

        opt_logit = (
            logit
            - np.where(photo_amt == 0, 1.85, np.where(photo_amt <= 2, 0.78, 0.35))
            - np.where(desc_len < 120, 0.42, 0.16)
            - 0.16 * unk_med
        )
        opt_probs = 1.0 / (1.0 + np.exp(-np.clip(opt_logit, -10.0, 10.0)))
        df["modifiable_uplift_potential"] = np.round(np.maximum(0.0, probs - opt_probs), 4)
        df["primary_image_relpath"] = np.where(
            df["PhotoAmt"] > 0,
            "petfinder-adoption-prediction/train_images/" + df["PetID"].astype(str) + "-1.jpg",
            "",
        )

        self._normalize_catalog(df)
        self._build_fallback_twin_index()
        self.mode = "demo_fallback"
        self.model_loaded = False
        self.bundle_mb = 0.0

    def _make_minimal_synthetic_catalog(self) -> pd.DataFrame:
        rows = [
            ("86e1089a3", "Nibble", 2, 3, 299, 0, 1, 1, 7, 0, 1, 1, 2, 2, 2, 1, 1, 100, 41326, "rescuer_selangor_01", 1, 0, "Gentle tabby kitten rescued in Petaling Jaya.", 2),
            ("3422e4906", "Brisco", 1, 24, 307, 0, 1, 2, 7, 0, 2, 2, 3, 3, 3, 2, 1, 0, 41336, "rescuer_johor_01", 0, 0, "Needs medical checkup.", 4),
            ("a1b2c3d4e", "Kopi", 1, 30, 307, 0, 2, 2, 0, 0, 3, 1, 1, 1, 1, 1, 1, 50, 41326, "rescuer_selangor_01", 1, 0, "Calm brown kampong dog waiting 4 months at shelter.", 4),
            ("f1e2d3c4b", "Milo", 2, 18, 266, 0, 1, 3, 7, 0, 2, 2, 3, 3, 3, 1, 3, 0, 41327, "rescuer_penang_01", 1, 0, "Three bonded siblings rescued near Penang market.", 4),
            ("b2c3d4e5f", "Luna", 2, 42, 265, 0, 2, 1, 0, 0, 2, 2, 1, 1, 1, 2, 1, 0, 41401, "rescuer_kl_01", 2, 0, "Senior black cat recovering from minor paw injury.", 4),
            ("c3d4e5f6a", "Biscuit", 1, 14, 307, 0, 1, 3, 5, 0, 2, 1, 2, 2, 3, 1, 2, 0, 41330, "rescuer_perak_01", 0, 0, "Shy litter pair needing boarding and vaccines.", 4),
        ]
        cols = [
            "PetID", "Name", "Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
            "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity",
            "Fee", "State", "RescuerID", "PhotoAmt", "VideoAmt", "Description", "AdoptionSpeed",
        ]
        return pd.DataFrame(rows, columns=cols)

    def _normalize_catalog(self, df: pd.DataFrame) -> None:
        df = df.copy()
        df["PetID"] = df["PetID"].astype(str)
        df["RescuerID"] = df["RescuerID"].astype(str)
        if "Name" not in df.columns:
            df["Name"] = "Unnamed Rescue"
        df["Name"] = df["Name"].fillna("Unnamed Rescue").astype(str).replace("", "Unnamed Rescue")
        if "Description" not in df.columns:
            df["Description"] = ""
        df["Description"] = df["Description"].fillna("").astype(str)
        for col, default in (("Breed2", 0), ("Color2", 0), ("Color3", 0), ("VideoAmt", 0)):
            if col not in df.columns:
                df[col] = default
            else:
                df[col] = df[col].fillna(default).astype(int)
        if "TypeName" not in df.columns:
            df["TypeName"] = np.where(df["Type"].astype(int) == 1, "Dog", "Cat")
        if "BreedName" not in df.columns:
            df["BreedName"] = df["Breed1"].astype(int).map(self.breed_map).fillna("Mixed Breed")
        if "ColorName" not in df.columns:
            df["ColorName"] = df["Color1"].astype(int).map(self.color_map).fillna("Mixed Coat")
        if "StateName" not in df.columns:
            df["StateName"] = df["State"].astype(int).map(self.state_map).fillna("Selangor")
        if "primary_image_relpath" not in df.columns:
            df["primary_image_relpath"] = np.where(
                df["PhotoAmt"].fillna(0).astype(int) > 0,
                "petfinder-adoption-prediction/train_images/" + df["PetID"] + "-1.jpg",
                "",
            )
        if "est_monthly_care_rm" not in df.columns:
            care_cfg = self.business_formulas.get("care_cost_rm")
            df["est_monthly_care_rm"] = [
                estimate_monthly_care_rm(int(t), int(ms), int(h), int(q), int(v), int(d), int(s), formulas=care_cfg)
                for t, ms, h, q, v, d, s in zip(
                    df["Type"], df["MaturitySize"], df["Health"], df["Quantity"],
                    df["Vaccinated"], df["Dewormed"], df["Sterilized"],
                )
            ]
        if "funding_priority_score" not in df.columns:
            df["funding_priority_score"] = np.round(df["prob_long_stay"] * df["est_monthly_care_rm"], 2)
        if "expected_stay_days" not in df.columns:
            df["expected_stay_days"] = [
                expected_stay_days_for_class(int(c), self.business_formulas)
                for c in df.get("pred_speed_class", pd.Series([2] * len(df)))
            ]
        if "modifiable_uplift_potential" not in df.columns:
            df["modifiable_uplift_potential"] = 0.0

        # Documented Risk Exposure per RM 100/mo of Care (P0-6)
        df["risk_per_100rm"] = np.round(
            df["prob_long_stay"].astype(np.float64) / np.maximum(df["est_monthly_care_rm"].astype(np.float64) / 100.0, 0.01),
            4,
        )

        self.catalog_df = df
        records = df.to_dict(orient="records")
        self.pet_lookup = {str(r["PetID"]): r for r in records}
        self._pick_featured_examples()

    def _pick_featured_examples(self) -> None:
        df = self.catalog_df
        if df.empty:
            self.featured_pet_ids = []
            return
        chosen: list[str] = []

        def _has_disk_image(pet_id: str, rel: str) -> bool:
            return resolve_pet_image_path(self.data_dir, pet_id, rel) is not None

        cand1 = df[
            (df["Type"] == 1) & (df["PhotoAmt"] >= 1) & (df["PhotoAmt"] <= 2) & (df["Age"] >= 12) & (df["prob_long_stay"] >= 0.45)
        ].sort_values("funding_priority_score", ascending=False)
        for _, r in cand1.head(40).iterrows():
            if _has_disk_image(str(r["PetID"]), str(r.get("primary_image_relpath", ""))):
                chosen.append(str(r["PetID"]))
                break

        cand2 = df[
            (df["Type"] == 2) & (df["PhotoAmt"] >= 1) & (df["prob_long_stay"] >= 0.42) & (~df["PetID"].isin(chosen))
        ].sort_values("funding_priority_score", ascending=False)
        for _, r in cand2.head(40).iterrows():
            if _has_disk_image(str(r["PetID"]), str(r.get("primary_image_relpath", ""))):
                chosen.append(str(r["PetID"]))
                break

        cand3 = df[
            (df["PhotoAmt"] == 0) & (df["prob_long_stay"] >= 0.50) & (~df["PetID"].isin(chosen))
        ].sort_values("funding_priority_score", ascending=False)
        for _, r in cand3.head(10).iterrows():
            chosen.append(str(r["PetID"]))
            break

        if len(chosen) < 3:
            for pid in df.sort_values("funding_priority_score", ascending=False)["PetID"].astype(str):
                if pid not in chosen:
                    chosen.append(pid)
                if len(chosen) >= 3:
                    break
        self.featured_pet_ids = chosen[:3]

    def _build_fallback_twin_index(self) -> None:
        df = self.catalog_df
        if df.empty:
            return
        pool = df[(df["prob_long_stay"] >= 0.35) & (df["PhotoAmt"] >= 1)].sort_values(
            "funding_priority_score", ascending=False
        ).head(600)
        if pool.empty:
            pool = df.head(200)

        vecs, ids = [], []
        for _, r in pool.iterrows():
            v = np.zeros(32, dtype=np.float32)
            color1 = int(r.get("Color1", 1))
            color_map_idx = {1: 20, 2: 2, 3: 3, 4: 4, 5: 25, 6: 13, 7: 27}
            v[color_map_idx.get(color1, 2)] = 1.0
            v[12 + (int(r.get("Type", 1)) % 4)] = 0.6
            v[16 + (int(r.get("FurLength", 1)) % 4)] = 0.4
            v[28 + (int(r.get("MaturitySize", 2)) % 4)] = 0.5
            norm = float(np.linalg.norm(v))
            vecs.append(v / norm if norm > 1e-8 else v)
            ids.append(str(r["PetID"]))
        self.twin_embeddings = np.vstack(vecs).astype(np.float32) if vecs else None
        self.twin_pet_ids = ids

    # ------------------------------------------------------------------
    # Catalog formatting & queries
    # ------------------------------------------------------------------
    def _row_to_pet_card(
        self,
        row: dict[str, Any],
        funded_map: dict[str, float] | None = None,
        care_multiplier: float = 1.0,
    ) -> dict[str, Any]:
        pet_id = str(row["PetID"])
        prob = float(row.get("prob_long_stay", 0.35))
        base_rm = float(row.get("est_monthly_care_rm", 190.0))
        scaled_rm = round(base_rm * care_multiplier, 2)
        priority = round(prob * scaled_rm, 2)
        risk_per_100 = round(prob / max(scaled_rm / 100.0, 0.01), 4)
        photo_amt = int(row.get("PhotoAmt", 0))
        paw = _opt_float(row.get("pawpularity_score"))
        paw_val = None if paw is None else round(paw, 1)

        top_factors: list[dict[str, Any]] = []
        raw_top = row.get("top_risk_factors_json")
        if isinstance(raw_top, str) and raw_top.strip():
            try:
                parsed = json.loads(raw_top)
                if isinstance(parsed, list):
                    top_factors = parsed[:5]
            except json.JSONDecodeError:
                top_factors = []

        return {
            "pet_id": pet_id,
            "rescuer_id": str(row.get("RescuerID", "")),
            "name": str(row.get("Name") or "Unnamed Rescue"),
            "type": int(row.get("Type", 1)),
            "type_name": str(row.get("TypeName") or ("Dog" if int(row.get("Type", 1)) == 1 else "Cat")),
            "age": int(row.get("Age", 12)),
            "breed1": int(row.get("Breed1", 307)),
            "breed2": int(row.get("Breed2", 0) or 0),
            "breed_name": str(row.get("BreedName") or "Mixed Breed"),
            "gender": int(row.get("Gender", 1)),
            "gender_name": GENDER_NAMES.get(int(row.get("Gender", 1)), "Unknown"),
            "color1": int(row.get("Color1", 1)),
            "color2": int(row.get("Color2", 0) or 0),
            "color3": int(row.get("Color3", 0) or 0),
            "color_name": str(row.get("ColorName") or "Mixed Coat"),
            "maturity_size": int(row.get("MaturitySize", 2)),
            "fur_length": int(row.get("FurLength", 1)),
            "vaccinated": int(row.get("Vaccinated", 3)),
            "dewormed": int(row.get("Dewormed", 3)),
            "sterilized": int(row.get("Sterilized", 3)),
            "health": int(row.get("Health", 1)),
            "health_name": HEALTH_NAMES.get(int(row.get("Health", 1)), "Healthy"),
            "quantity": int(row.get("Quantity", 1)),
            "fee": round(float(row.get("Fee", 0.0)), 2),
            "state": int(row.get("State", 41326)),
            "state_name": str(row.get("StateName") or "Selangor"),
            "photo_amt": photo_amt,
            "video_amt": int(row.get("VideoAmt", 0) or 0),
            "description": str(row.get("Description") or ""),
            "image_url": f"/api/images/{pet_id}",
            "has_image": photo_amt > 0,
            "prob_long_stay": round(prob, 4),
            "pred_speed_class": int(row.get("pred_speed_class", 4 if prob >= 0.45 else 2)),
            "expected_stay_days": round(
                float(row.get("expected_stay_days", expected_stay_days_for_class(int(row.get("pred_speed_class", 2)), self.business_formulas))),
                1,
            ),
            "est_monthly_care_rm": scaled_rm,
            "funding_priority_score": priority,
            "risk_per_100rm": risk_per_100,
            "pawpularity_score": paw_val,
            "modifiable_uplift_potential": round(float(row.get("modifiable_uplift_potential", 0.0)), 4),
            "urgency_tier": _urgency_tier(prob),
            "funded_rm": round(float((funded_map or {}).get(pet_id, 0.0)), 2),
            "goal_rm": round(sum(m["amount_rm"] for m in STANDARD_MILESTONES), 2),
            "top_risk_factors": top_factors,
        }

    def list_rescuers(self, limit: int = 25) -> list[dict[str, Any]]:
        if self._rescuers_cache is not None:
            return self._rescuers_cache[:limit]
        df = self.catalog_df
        if df.empty:
            return []
        grouped = (
            df.groupby("RescuerID", as_index=False)
            .agg(
                pet_count=("PetID", "count"),
                high_risk_count=("prob_long_stay", lambda s: int((s >= 0.45).sum())),
                avg_long_stay_risk=("prob_long_stay", "mean"),
                total_monthly_rm_at_risk=("funding_priority_score", "sum"),
                dominant_state=("StateName", "first"),
                dog_count=("Type", lambda s: int((s == 1).sum())),
                cat_count=("Type", lambda s: int((s == 2).sum())),
            )
            .sort_values(["total_monthly_rm_at_risk", "pet_count"], ascending=[False, False])
            .head(100)
        )
        res: list[dict[str, Any]] = []
        for idx, r in enumerate(grouped.to_dict(orient="records"), start=1):
            rid = str(r["RescuerID"])
            sample_ids = (
                df[df["RescuerID"] == rid]
                .sort_values("funding_priority_score", ascending=False)["PetID"]
                .astype(str)
                .head(3)
                .tolist()
            )
            res.append(
                {
                    "rescuer_id": rid,
                    "display_name": f"{r['dominant_state']} Shelter Cohort #{idx} ({rid[:6]})",
                    "pet_count": int(r["pet_count"]),
                    "high_risk_count": int(r["high_risk_count"]),
                    "avg_long_stay_risk": round(float(r["avg_long_stay_risk"]), 4),
                    "total_monthly_rm_at_risk": round(float(r["total_monthly_rm_at_risk"]), 2),
                    "dominant_state": str(r["dominant_state"]),
                    "dog_count": int(r["dog_count"]),
                    "cat_count": int(r["cat_count"]),
                    "sample_pet_ids": sample_ids,
                }
            )
        self._rescuers_cache = res
        return res[:limit]

    def query_pets(
        self,
        *,
        rescuer_id: str | None = None,
        state: str | None = None,
        pet_type: int | None = None,
        min_risk: float | None = None,
        search: str | None = None,
        sort_by: str = "funding_priority",
        limit: int = 24,
        offset: int = 0,
        care_multiplier: float = 1.0,
        funded_map: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        df = self.catalog_df
        if rescuer_id:
            df = df[df["RescuerID"] == rescuer_id]
        if state and state.lower() != "all":
            df = df[df["StateName"].str.lower() == state.lower()]
        if pet_type in (1, 2):
            df = df[df["Type"] == pet_type]
        if min_risk is not None:
            df = df[df["prob_long_stay"] >= float(min_risk)]
        if search:
            q = search.strip().lower()
            if q:
                mask = (
                    df["Name"].str.lower().str.contains(q, regex=False)
                    | df["BreedName"].str.lower().str.contains(q, regex=False)
                    | df["PetID"].str.lower().str.contains(q, regex=False)
                    | df["StateName"].str.lower().str.contains(q, regex=False)
                )
                df = df[mask]

        # Honest documented sorting (P0-6: risk_per_rm genuinely sorts by prob_long_stay / RM 100 care)
        sort_map = {
            "funding_priority": ("funding_priority_score", False),
            "risk_desc": ("prob_long_stay", False),
            "uplift_desc": ("modifiable_uplift_potential", False),
            "risk_per_rm": ("risk_per_100rm", False),
            "photos_asc": ("PhotoAmt", True),
            "age_desc": ("Age", False),
        }
        col, asc = sort_map.get(sort_by, ("funding_priority_score", False))
        if col in df.columns:
            df = df.sort_values([col, "prob_long_stay"], ascending=[asc, False])

        total = int(len(df))
        page = df.iloc[offset : offset + limit]
        items = [
            self._row_to_pet_card(r, funded_map=funded_map, care_multiplier=care_multiplier)
            for r in page.to_dict(orient="records")
        ]
        featured = [
            self._row_to_pet_card(self.pet_lookup[pid], funded_map=funded_map, care_multiplier=care_multiplier)
            for pid in self.featured_pet_ids
            if pid in self.pet_lookup
        ]
        available_states = sorted(self.catalog_df["StateName"].dropna().unique().tolist()) if not self.catalog_df.empty else []

        return {
            "mode": self.mode,
            "total": total,
            "limit": limit,
            "offset": offset,
            "items": items,
            "featured_examples": featured,
            "available_states": available_states,
        }

    # ------------------------------------------------------------------
    # Real-time Tabular Scoring + Exact TreeSHAP + Strictly Isolated Counterfactuals
    # ------------------------------------------------------------------
    def _calibrate_raw_score(self, raw_score: float) -> float:
        raw_prob = _sigmoid(raw_score)
        cal = self.calibrator
        if not cal:
            return raw_prob
        ctype = str(cal.get("type", cal.get("method", ""))).lower()
        if "x_thresholds" in cal and "y_values" in cal:
            xs = np.asarray(cal["x_thresholds"], dtype=np.float64)
            ys = np.asarray(cal["y_values"], dtype=np.float64)
            inp = raw_prob if float(xs.min()) >= 0.0 and float(xs.max()) <= 1.0 else raw_score
            return float(np.clip(np.interp(inp, xs, ys), 0.001, 0.999))
        if "coef" in cal and "intercept" in cal:
            coef = float(cal["coef"])
            intercept = float(cal["intercept"])
            base_in = raw_prob if "prob" in ctype else raw_score
            return float(np.clip(_sigmoid(coef * base_in + intercept), 0.001, 0.999))
        return raw_prob

    def _project_text_and_sentiment(self, description: str, txt: dict[str, float]) -> tuple[np.ndarray, dict[str, float]]:
        svd_dim = int(self._tp_svd_components.shape[0]) if self._tp_svd_components.ndim == 2 else 0
        if svd_dim > 0 and self._tp_vocab:
            toks = TOKEN_RE.findall((description or "").lower())
            grams = list(toks)
            if len(toks) >= 2:
                grams.extend(f"{toks[i]} {toks[i + 1]}" for i in range(len(toks) - 1))
            counts: dict[int, int] = {}
            vocab = self._tp_vocab
            max_idx = self._tp_svd_components.shape[1]
            for g in grams:
                idx = vocab.get(g)
                if idx is not None and idx < max_idx:
                    counts[idx] = counts.get(idx, 0) + 1
            if not counts:
                svd_vec = np.zeros(svd_dim, dtype=np.float32)
            else:
                idxs = np.fromiter(counts.keys(), dtype=np.int32)
                tfs = np.fromiter(counts.values(), dtype=np.float32)
                weights = 1.0 + np.log(tfs)
                if len(self._tp_idf) >= max_idx:
                    weights = weights * self._tp_idf[idxs]
                norm = float(np.linalg.norm(weights))
                if norm > 1e-12:
                    weights /= norm
                svd_vec = (self._tp_svd_components[:, idxs] @ weights).astype(np.float32)
        else:
            svd_vec = np.zeros(svd_dim, dtype=np.float32)

        sur = self._tp_sent_surrogate
        if sur and len(sur["score_coef"]) == svd_dim + 3:
            x_sur = np.concatenate(
                [
                    svd_vec,
                    np.array(
                        [
                            math.log1p(txt["desc_len"]),
                            math.log1p(txt["desc_word_count"]),
                            txt["desc_sentiment_proxy"],
                        ],
                        dtype=np.float32,
                    ),
                ]
            )
            sent_vals = {
                "sent_score": float(np.clip(np.dot(sur["score_coef"], x_sur) + sur["score_intercept"], -1.0, 1.0)),
                "sent_magnitude": float(max(0.0, np.dot(sur["mag_coef"], x_sur) + sur["mag_intercept"])),
                "sent_n_sentences": float(max(0.0, np.dot(sur["nsent_coef"], x_sur) + sur["nsent_intercept"])),
            }
        else:
            sent_vals = {
                "sent_score": float(txt["desc_sentiment_proxy"]),
                "sent_magnitude": float(min(5.0, txt["desc_word_count"] / 25.0)),
                "sent_n_sentences": float(max(1.0, txt["desc_line_count"])),
            }
        return svd_vec, sent_vals

    def _hydrate_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Hydrate ALL 87 model inputs from shelter_catalog.parquet when pet_id is supplied (P0-4)."""
        merged: dict[str, Any] = {}
        pet_id = payload.get("pet_id")
        if pet_id and str(pet_id) in self.pet_lookup:
            row = self.pet_lookup[str(pet_id)]
            catalog_map = {
                "name": row.get("Name"),
                "type": row.get("Type"),
                "age": row.get("Age"),
                "breed1": row.get("Breed1"),
                "breed2": row.get("Breed2", 0),
                "gender": row.get("Gender"),
                "color1": row.get("Color1"),
                "color2": row.get("Color2", 0),
                "color3": row.get("Color3", 0),
                "maturity_size": row.get("MaturitySize"),
                "fur_length": row.get("FurLength"),
                "vaccinated": row.get("Vaccinated"),
                "dewormed": row.get("Dewormed"),
                "sterilized": row.get("Sterilized"),
                "health": row.get("Health"),
                "quantity": row.get("Quantity"),
                "state": row.get("State"),
                "fee": row.get("Fee"),
                "photo_amt": row.get("PhotoAmt"),
                "video_amt": row.get("VideoAmt", 0),
                "description": row.get("Description"),
                "sent_score": _opt_float(row.get("sent_score")),
                "sent_magnitude": _opt_float(row.get("sent_magnitude")),
                "sent_n_sentences": _opt_float(row.get("sent_n_sentences")),
            }
            for col in ALL_VISION_COLS:
                catalog_map[col] = _opt_float(row.get(col))
            merged.update(catalog_map)

        # Overlay ONLY explicitly supplied non-None user fields
        for k, v in payload.items():
            if v is not None:
                merged[k] = v
        return merged

    def _build_feature_dict(self, payload: dict[str, Any]) -> dict[str, float]:
        merged = self._hydrate_payload(payload)
        desc = str(merged.get("description") or "")
        txt = _extract_text_signals(desc)
        svd_vec, sent_sur = self._project_text_and_sentiment(desc, txt)

        age = float(np.clip(float(merged.get("age", 18)), 0.0, 300.0))
        vacc = int(merged.get("vaccinated", 3))
        deworm = int(merged.get("dewormed", 3))
        steril = int(merged.get("sterilized", 3))
        unk_med = float((vacc == 3) + (deworm == 3) + (steril == 3))
        breed1 = int(merged.get("breed1", 307))
        breed2 = int(merged.get("breed2", 0))
        is_mixed = 1.0 if (breed1 == 307 or breed2 > 0) else 0.0
        c1 = int(merged.get("color1", 1))
        c2 = int(merged.get("color2", 0))
        c3 = int(merged.get("color3", 0))
        qty = float(np.clip(float(merged.get("quantity", 1)), 1.0, 20.0))
        state = int(merged.get("state", 41326))
        photo_amt = float(np.clip(float(merged.get("photo_amt", 1)), 0.0, 30.0))
        video_amt = float(np.clip(float(merged.get("video_amt", 0)), 0.0, 10.0))
        fee = float(np.clip(float(merged.get("fee", 0.0)), 0.0, 5000.0))

        # Use sentiment surrogate if description was edited away from catalog or sentiment absent
        sent_score = float(merged["sent_score"]) if not _is_nan(merged.get("sent_score")) else sent_sur["sent_score"]
        sent_mag = float(merged["sent_magnitude"]) if not _is_nan(merged.get("sent_magnitude")) else sent_sur["sent_magnitude"]
        sent_ns = float(merged["sent_n_sentences"]) if not _is_nan(merged.get("sent_n_sentences")) else sent_sur["sent_n_sentences"]

        feats: dict[str, float] = {
            # Immutable (23)
            "Type": float(merged.get("type", 1)),
            "Age": age,
            "age_log1p": float(math.log1p(age)),
            "age_bucket": _age_to_bucket(age),
            "Breed1": float(breed1),
            "Breed2": float(breed2),
            "is_mixed_breed": is_mixed,
            "breed1_freq": float(self._tp_breed1_freq.get(str(breed1), 0.0)),
            "Gender": float(merged.get("gender", 1)),
            "Color1": float(c1),
            "Color2": float(c2),
            "Color3": float(c3),
            "num_colors": float((c1 > 0) + (c2 > 0) + (c3 > 0)),
            "MaturitySize": float(merged.get("maturity_size", 2)),
            "FurLength": float(merged.get("fur_length", 1)),
            "Vaccinated": float(vacc),
            "Dewormed": float(deworm),
            "Sterilized": float(steril),
            "Health": float(merged.get("health", 1)),
            "Quantity": qty,
            "is_litter": 1.0 if qty > 1.0 else 0.0,
            "State": float(state),
            "state_freq": float(self._tp_state_freq.get(str(state), 0.0)),
            # Modifiable listing (21)
            "PhotoAmt": photo_amt,
            "has_photo": 1.0 if photo_amt > 0.0 else 0.0,
            "VideoAmt": video_amt,
            "has_name": _has_valid_name(merged.get("name", "Shelter Pet")),
            "Fee": fee,
            "has_fee": 1.0 if fee > 0.0 else 0.0,
            "fee_log1p": float(math.log1p(fee)),
            "medical_info_unknown_count": unk_med,
            **txt,
            "sent_score": sent_score,
            "sent_magnitude": sent_mag,
            "sent_n_sentences": sent_ns,
        }

        # Explicit canonical units ONLY — zero unit-guessing heuristics (P0-4)
        for col in ALL_VISION_COLS:
            if photo_amt <= 0.0:
                feats[col] = float("nan")
            else:
                raw = merged.get(col)
                if _is_nan(raw):
                    feats[col] = float(self._tp_vision_medians.get(col, float("nan")))
                else:
                    feats[col] = float(raw)

        prefix = str(self.text_pipeline.get("feature_prefix", "text_svd_"))
        for i, val in enumerate(svd_vec.tolist()):
            feats[f"{prefix}{i}"] = float(val)

        return feats

    def _predict_single(
        self,
        feats: dict[str, float],
        *,
        include_shap: bool = True,
        include_speed: bool = True,
    ) -> tuple[float, int, float, list[dict[str, Any]]]:
        if self.mode == "live_ml" and self.lgb_long_stay is not None:
            names = self.feature_names
            row_vec = np.array([[feats.get(f, float("nan")) for f in names]], dtype=np.float32)
            raw_score = float(self.lgb_long_stay.predict(row_vec, raw_score=True, num_threads=1)[0])
            prob = self._calibrate_raw_score(raw_score)

            base_val = 0.0
            shap_items: list[dict[str, Any]] = []
            if include_shap:
                contrib = self.lgb_long_stay.predict(row_vec, pred_contrib=True, num_threads=1)[0]
                base_val = float(contrib[-1])
                for f_name, val in zip(names, contrib[:-1]):
                    group = "modifiable" if (f_name in self.modifiable_features or f_name.startswith("text_svd_")) else "immutable"
                    raw_cur = feats.get(f_name)
                    cur_val = None if _is_nan(raw_cur) else round(float(raw_cur), 4)
                    shap_items.append(
                        {
                            "feature": f_name,
                            "label": _format_feature_label(f_name),
                            "group": group,
                            "shap_value": round(float(val), 4),
                            "current_value": cur_val,
                        }
                    )
                shap_items.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

            if include_speed and self.lgb_speed is not None:
                cont_speed = float(self.lgb_speed.predict(row_vec, num_threads=1)[0])
                cuts = self.manifest.get("qwk_thresholds", [1.71146, 2.16534, 2.48568, 2.87028])
                speed_cls = int(sum(cont_speed > float(t) for t in cuts))
            else:
                speed_cls = 4 if prob >= 0.45 else (3 if prob >= 0.30 else (2 if prob >= 0.18 else 1))
            return prob, speed_cls, round(base_val, 4), shap_items[:12]

        # Honest empirically-calibrated demo_fallback additive log-odds model (monotone in PhotoAmt!)
        base_val = -0.92
        photo_amt = feats["PhotoAmt"]
        age = feats["Age"]
        paw = 38.0 if _is_nan(feats.get("pawpularity_score")) else float(feats["pawpularity_score"])
        blur_p = 0.18 if _is_nan(feats.get("photo_blur_prob")) else float(feats["photo_blur_prob"])
        desc_len = feats["desc_len"]
        unk_med = feats["medical_info_unknown_count"]

        # Strictly monotonically non-increasing photo contribution across PhotoAmt = 0..10
        photo_contrib = 1.38 if photo_amt <= 0 else round(0.45 - 0.16 * min(photo_amt, 8.0), 4)

        contributions = [
            ("PhotoAmt", "modifiable", photo_contrib, int(photo_amt)),
            (
                "pawpularity_score",
                "modifiable",
                round((42.0 - paw) * 0.015, 4) if photo_amt > 0 else 0.18,
                round(paw, 1) if photo_amt > 0 else None,
            ),
            (
                "photo_blur_prob",
                "modifiable",
                round((blur_p - 0.15) * 0.65, 4) if photo_amt > 0 else 0.0,
                round(blur_p, 2) if photo_amt > 0 else None,
            ),
            (
                "desc_len",
                "modifiable",
                0.34 if desc_len < 60 else (-0.22 if desc_len >= 240 else 0.04),
                int(desc_len),
            ),
            (
                "desc_has_adoption_cta",
                "modifiable",
                -0.16 if feats["desc_has_adoption_cta"] > 0.5 else 0.14,
                "Yes" if feats["desc_has_adoption_cta"] > 0.5 else "Missing",
            ),
            (
                "desc_has_personality_story",
                "modifiable",
                -0.14 if feats["desc_has_personality_story"] > 0.5 else 0.11,
                "Yes" if feats["desc_has_personality_story"] > 0.5 else "Missing",
            ),
            ("medical_info_unknown_count", "modifiable", round(0.18 * unk_med, 4), int(unk_med)),
            (
                "Fee",
                "modifiable",
                0.22 if feats["Fee"] > 150 else (-0.05 if 1 <= feats["Fee"] <= 100 else 0.04),
                round(feats["Fee"], 0),
            ),
            (
                "Age",
                "immutable",
                0.66 if age >= 36 else (0.42 if age >= 7 else (-0.45 if age <= 3 else 0.05)),
                f"{int(age)} mo",
            ),
            (
                "is_mixed_breed",
                "immutable",
                0.26 if (feats["Type"] == 1 and feats["is_mixed_breed"] > 0.5) else (-0.08 if feats["is_mixed_breed"] < 0.5 else 0.05),
                "Mixed Breed" if feats["is_mixed_breed"] > 0.5 else "Single Breed",
            ),
            (
                "Health",
                "immutable",
                0.55 if feats["Health"] >= 3 else (0.38 if feats["Health"] == 2 else -0.04),
                HEALTH_NAMES.get(int(feats["Health"]), "Healthy"),
            ),
            ("Quantity", "immutable", 0.30 if feats["Quantity"] >= 2 else -0.03, int(feats["Quantity"])),
            (
                "State",
                "immutable",
                -0.06 if int(feats["State"]) in (41326, 41401) else 0.22,
                self.state_map.get(int(feats["State"]), str(int(feats["State"]))),
            ),
        ]

        total_logit = base_val + sum(c[2] for c in contributions)
        prob = _sigmoid(total_logit)
        speed_cls = 4 if prob >= 0.45 else (3 if prob >= 0.30 else (2 if prob >= 0.18 else (1 if prob >= 0.10 else 0)))

        shap_items = [
            {
                "feature": f_name,
                "label": _format_feature_label(f_name),
                "group": group,
                "shap_value": round(float(val), 4),
                "current_value": cur_val,
            }
            for f_name, group, val, cur_val in sorted(contributions, key=lambda t: abs(t[2]), reverse=True)
        ]
        return prob, speed_cls, base_val, shap_items

    def _apply_photo_count_only(self, feats: dict[str, float], target_photos: int, cur_photos: int) -> None:
        """Strictly isolated PhotoAmt lever — NEVER alters pawpularity/blur/eyes unless transitioning 0 <-> >=1 (P0-5)."""
        feats["PhotoAmt"] = float(target_photos)
        feats["has_photo"] = 1.0 if target_photos > 0 else 0.0
        if target_photos <= 0:
            for col in ALL_VISION_COLS:
                feats[col] = float("nan")
        elif cur_photos <= 0:
            # Transitioning 0 -> >=1 requires valid baseline vision medians for newly uploaded photos
            for col in ALL_VISION_COLS:
                if _is_nan(feats.get(col)):
                    feats[col] = float(self._tp_vision_medians.get(col, 37.0 if col == "pawpularity_score" else 0.5))

    def _apply_photo_quality_only(self, feats: dict[str, float], target_paw: float, cur_paw: float) -> None:
        """Strictly isolated Pawpularity lever — NEVER improves blur/occlusion when target_paw <= cur_paw (P0-5)."""
        if feats.get("PhotoAmt", 0.0) <= 0.0:
            return
        feats["pawpularity_score"] = float(target_paw)
        if target_paw > cur_paw:
            # Scale improvement proportionally to quality uplift; never mutate when lowering/holding quality
            gain_frac = min(1.0, (target_paw - cur_paw) / 30.0)
            if not _is_nan(feats.get("photo_blur_prob")):
                feats["photo_blur_prob"] = float(feats["photo_blur_prob"] * (1.0 - 0.5 * gain_frac))
            if not _is_nan(feats.get("photo_occlusion_prob")):
                feats["photo_occlusion_prob"] = float(feats["photo_occlusion_prob"] * (1.0 - 0.5 * gain_frac))

    def score_pet(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Score a pet and run strictly isolated, immutable-locked counterfactual simulations (P0-4 & P0-5)."""
        t0 = time.perf_counter()
        merged = self._hydrate_payload(payload)
        base_feats = self._build_feature_dict(merged)
        prob, speed_cls, base_val, shap_items = self._predict_single(base_feats)

        sim_feats = dict(base_feats)
        changes: dict[str, Any] = {}
        recs: list[dict[str, Any]] = []

        # Determine whether caller passed explicit isolated slider levers vs default preview mode
        explicit_sim = any(
            payload.get(k) is not None
            for k in ("sim_photo_amt", "sim_pawpularity_score", "sim_resolve_unknown_medical", "sim_add_story_and_cta", "sim_fee")
        )

        cur_photos = int(base_feats["PhotoAmt"])
        med_paw = float(self._tp_vision_medians.get("pawpularity_score", 37.0))
        cur_paw_raw = base_feats.get("pawpularity_score")
        cur_paw = med_paw if _is_nan(cur_paw_raw) else float(cur_paw_raw)

        # 1) Isolated Photo Count Lever
        target_photos = int(payload["sim_photo_amt"]) if payload.get("sim_photo_amt") is not None else (
            cur_photos if explicit_sim else max(cur_photos, 6)
        )
        if target_photos != cur_photos:
            test_f = dict(base_feats)
            self._apply_photo_count_only(test_f, target_photos, cur_photos)
            p_after, _, _, _ = self._predict_single(test_f, include_shap=False, include_speed=False)
            self._apply_photo_count_only(sim_feats, target_photos, cur_photos)
            changes["PhotoAmt"] = {"from": cur_photos, "to": target_photos}
            recs.append(
                {
                    "lever": "PhotoAmt",
                    "label": "Adjust Shelter Photo Count",
                    "current_value": f"{cur_photos} photos",
                    "target_value": f"{target_photos} photos",
                    "estimated_risk_delta": round(prob - p_after, 4),
                    "action_tip": "Upload 5-7 varied daylight portraits (front face, eyes visible, playful pose).",
                }
            )

        # 2) Isolated Photo Appeal (Pawpularity) Lever
        if payload.get("sim_pawpularity_score") is not None:
            target_paw = float(payload["sim_pawpularity_score"])
            want_paw = abs(target_paw - cur_paw) >= 0.5 and target_photos > 0
        elif not explicit_sim:
            target_paw = max(cur_paw, 68.0)
            want_paw = target_photos > 0 and (target_paw - cur_paw) >= 1.0
        else:
            target_paw = cur_paw
            want_paw = False

        if want_paw:
            test_f = dict(base_feats)
            if cur_photos == 0 and target_photos > 0:
                self._apply_photo_count_only(test_f, target_photos, cur_photos)
            self._apply_photo_quality_only(test_f, target_paw, cur_paw)
            p_after, _, _, _ = self._predict_single(test_f, include_shap=False, include_speed=False)
            self._apply_photo_quality_only(sim_feats, target_paw, cur_paw)
            changes["pawpularity_score"] = {"from": round(cur_paw, 1), "to": round(target_paw, 1)}
            recs.append(
                {
                    "lever": "pawpularity_score",
                    "label": "Lead Photo Appeal (Pawpularity)",
                    "current_value": f"{cur_paw:.1f} / 100" if cur_photos > 0 else "No photo yet",
                    "target_value": f"{target_paw:.1f} / 100",
                    "estimated_risk_delta": round(prob - p_after, 4),
                    "action_tip": "Use Photo Clinic Auto-Enhance and clear eye-level framing.",
                }
            )

        # 3) Isolated Story & Bilingual CTA Lever
        want_story = (
            bool(payload["sim_add_story_and_cta"])
            if payload.get("sim_add_story_and_cta") is not None
            else (not explicit_sim and (base_feats["desc_len"] < 260 or base_feats["desc_has_adoption_cta"] < 0.5))
        )
        if want_story and (
            base_feats["desc_len"] < 420
            or base_feats["desc_has_adoption_cta"] < 0.5
            or base_feats["desc_has_personality_story"] < 0.5
            or base_feats["desc_has_medical_clarity"] < 0.5
        ):
            enriched_desc = (
                f"{str(merged.get('description') or '').strip()}\n"
                "Friendly, gentle, and affectionate rescue ready for a loving forever home in Malaysia.\n"
                "Vet checkup, vaccination, and deworming details confirmed. Please WhatsApp or contact us on PetFinder.my to adopt or sponsor care today."
            ).strip()
            enh_txt = _extract_text_signals(enriched_desc)
            enh_svd, enh_sent = self._project_text_and_sentiment(enriched_desc, enh_txt)
            prefix = str(self.text_pipeline.get("feature_prefix", "text_svd_"))

            test_f = dict(base_feats)
            for target_dict in (test_f, sim_feats):
                target_dict["has_name"] = 1.0
                target_dict["desc_len"] = max(base_feats["desc_len"], enh_txt["desc_len"], 450.0)
                target_dict["desc_word_count"] = max(base_feats["desc_word_count"], enh_txt["desc_word_count"], 80.0)
                target_dict["desc_line_count"] = max(base_feats["desc_line_count"], enh_txt["desc_line_count"], 3.0)
                target_dict["desc_has_medical_clarity"] = 1.0
                target_dict["desc_has_personality_story"] = 1.0
                target_dict["desc_has_adoption_cta"] = 1.0
                target_dict["desc_sentiment_proxy"] = max(base_feats["desc_sentiment_proxy"], enh_txt["desc_sentiment_proxy"])
                target_dict["sent_score"] = max(base_feats["sent_score"], enh_sent["sent_score"])
                target_dict["sent_magnitude"] = max(base_feats["sent_magnitude"], enh_sent["sent_magnitude"])
                target_dict["sent_n_sentences"] = max(base_feats["sent_n_sentences"], enh_sent["sent_n_sentences"])
                for i, val in enumerate(enh_svd.tolist()):
                    target_dict[f"{prefix}{i}"] = float(val)

            p_after, _, _, _ = self._predict_single(test_f, include_shap=False, include_speed=False)
            changes["description_quality"] = {"from": f"{int(base_feats['desc_len'])} chars", "to": "Bilingual EN/BM story + CTA"}
            recs.append(
                {
                    "lever": "description_quality",
                    "label": "Complete Bilingual Story & Contact CTA",
                    "current_value": f"{int(base_feats['desc_len'])} chars",
                    "target_value": "450+ chars with story & WhatsApp/adopt CTA",
                    "estimated_risk_delta": round(prob - p_after, 4),
                    "action_tip": "Include personality traits, vet status, and a clear EN/BM adoption contact line.",
                }
            )

        # 4) Isolated Resolve Unknown Medical Fields Lever
        cur_unk = int(base_feats["medical_info_unknown_count"])
        want_resolve_med = (
            bool(payload["sim_resolve_unknown_medical"])
            if payload.get("sim_resolve_unknown_medical") is not None
            else (not explicit_sim and cur_unk > 0)
        )
        if want_resolve_med and cur_unk > 0:
            test_f = dict(base_feats)
            test_f["medical_info_unknown_count"] = 0.0
            p_after, _, _, _ = self._predict_single(test_f, include_shap=False, include_speed=False)
            sim_feats["medical_info_unknown_count"] = 0.0
            changes["medical_info_unknown_count"] = {"from": f"{cur_unk} 'Not Sure' fields", "to": "0 unknown (vet-confirmed)"}
            recs.append(
                {
                    "lever": "medical_info_unknown_count",
                    "label": "Confirm 'Not Sure' Vet Fields",
                    "current_value": f"{cur_unk} unknown",
                    "target_value": "Verified vet status",
                    "estimated_risk_delta": round(prob - p_after, 4),
                    "action_tip": "Confirm vaccination/deworming records so adopters aren't deterred by 'Not Sure' fields.",
                }
            )

        # 5) Isolated Adoption Fee Lever
        if payload.get("sim_fee") is not None and abs(float(payload["sim_fee"]) - base_feats["Fee"]) >= 0.5:
            new_fee = float(np.clip(float(payload["sim_fee"]), 0.0, 5000.0))
            test_f = dict(base_feats)
            for target_dict in (test_f, sim_feats):
                target_dict["Fee"] = new_fee
                target_dict["has_fee"] = 1.0 if new_fee > 0.0 else 0.0
                target_dict["fee_log1p"] = float(math.log1p(new_fee))
            p_after, _, _, _ = self._predict_single(test_f, include_shap=False, include_speed=False)
            changes["Fee"] = {"from": f"RM {base_feats['Fee']:.0f}", "to": f"RM {new_fee:.0f}"}
            recs.append(
                {
                    "lever": "Fee",
                    "label": "Transparent Adoption Fee Framing",
                    "current_value": f"RM {base_feats['Fee']:.0f}",
                    "target_value": f"RM {new_fee:.0f}",
                    "estimated_risk_delta": round(prob - p_after, 4),
                    "action_tip": "Clearly explain that nominal fees cover vaccination & deworming receipts.",
                }
            )

        # Strictly lock ALL 23 immutable biological/clinical features
        locked_immutables = sorted(self.immutable_features | set(IMMUTABLE_FEATURES))
        for imm in locked_immutables:
            if imm in base_feats:
                sim_feats[imm] = base_feats[imm]

        sim_prob, _, _, _ = self._predict_single(sim_feats, include_shap=False, include_speed=False)
        # Signed risk delta: positive means risk dropped, negative means risk increased
        risk_delta = round(prob - sim_prob, 4)
        signed_change_pts = round((sim_prob - prob) * 100.0, 2)
        rel_drop = round((risk_delta / max(prob, 1e-4)) * 100.0, 1)

        care_cfg = self.business_formulas.get("care_cost_rm")
        est_rm = estimate_monthly_care_rm(
            int(merged.get("type", 1)),
            int(merged.get("maturity_size", 2)),
            int(merged.get("health", 1)),
            int(merged.get("quantity", 1)),
            int(merged.get("vaccinated", 3)),
            int(merged.get("dewormed", 3)),
            int(merged.get("sterilized", 3)),
            base_multiplier=float(payload.get("care_cost_multiplier", 1.0)),
            formulas=care_cfg,
        )
        priority = round(prob * est_rm, 2)
        expected_days = expected_stay_days_for_class(int(speed_cls), self.business_formulas)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.pet_latencies_ms.append(elapsed_ms)

        recs.sort(key=lambda r: abs(r["estimated_risk_delta"]), reverse=True)
        return {
            "mode": self.mode,
            "latency_ms": elapsed_ms,
            "prob_long_stay": round(prob, 4),
            "pred_speed_class": int(speed_cls),
            "expected_stay_days": expected_days,
            "est_monthly_care_rm": est_rm,
            "funding_priority_score": priority,
            "urgency_tier": _urgency_tier(prob),
            "shap_base_value": round(base_val, 4),
            "shap_contributions": shap_items,
            "counterfactual": {
                "baseline_prob": round(prob, 4),
                "simulated_prob": round(sim_prob, 4),
                "risk_delta": risk_delta,
                "signed_change_pts": signed_change_pts,
                "relative_drop_pct": rel_drop,
                "immutable_locked": locked_immutables,
                "modifiable_changes": changes,
                "recommendations": recs,
                "simpsons_paradox_note": SIMPSONS_PARADOX_NOTE,
            },
        }

    # ------------------------------------------------------------------
    # Real-time Vision Scoring + Auto-Enhance + Non-Self Shelter Twin Matching
    # ------------------------------------------------------------------
    def _infer_vision(self, bgr: np.ndarray) -> tuple[float, dict[str, float], np.ndarray, dict[str, float]]:
        cv_metrics = compute_cv_photo_metrics(bgr)

        if self.mode == "live_ml" and self.vision_session is not None:
            tensor = preprocess_bgr_for_onnx(bgr, size=224)
            outputs = self.vision_session.run(None, {self.vision_input_name: tensor})
            out_by_name = dict(zip(self.vision_output_names, outputs))
            paw_arr = out_by_name.get("pawpularity", outputs[0])
            paw_raw = float(np.asarray(paw_arr).ravel()[0])
            paw_score = float(np.clip(paw_raw * 100.0 if paw_raw <= 1.2 else paw_raw, 1.0, 100.0))

            diag_arr = out_by_name.get("diagnostics_logits", outputs[1] if len(outputs) > 1 else np.zeros((1, 12)))
            diag_vals = np.asarray(diag_arr, dtype=np.float32).ravel()
            diag_probs = 1.0 / (1.0 + np.exp(-np.clip(diag_vals, -15.0, 15.0)))
            diag_map = {
                name: round(float(diag_probs[i]), 4) if i < len(diag_probs) else 0.0
                for i, name in enumerate(PAWPULARITY_DIAGNOSTICS)
            }

            emb_arr = out_by_name.get("embedding", outputs[2] if len(outputs) > 2 else np.zeros((1, 64), dtype=np.float32))
            emb = np.asarray(emb_arr, dtype=np.float32).ravel()
            norm = float(np.linalg.norm(emb))
            emb = emb / norm if norm > 1e-8 else emb
            return round(paw_score, 1), diag_map, emb, cv_metrics

        # Honest OpenCV photographic diagnostics in demo_fallback using canonical units
        sharp = cv_metrics["photo_cv_sharpness"]       # log1p(lap_var)
        bright = cv_metrics["photo_cv_brightness"]     # [0, 1]
        contrast = cv_metrics["photo_cv_contrast"]     # [0, 1]
        sat = cv_metrics["photo_cv_saturation"]        # [0, 1]
        center_ratio = cv_metrics["center_focus_ratio"]
        edge_d = cv_metrics["photo_cv_edge_density"]
        dark_border = cv_metrics["border_dark_frac"]
        aspect = cv_metrics["photo_cv_aspect_ratio"]

        blur_prob = float(np.clip(1.0 - sharp / 6.2, 0.04, 0.92))
        exposure_penalty = abs(bright - 0.52) / 0.52
        contrast_norm = float(np.clip(contrast / 0.26, 0.0, 1.2))
        subject_focus = float(np.clip(0.35 + 0.35 * min(center_ratio, 1.5) - 0.35 * dark_border, 0.12, 0.96))
        eyes_prob = float(np.clip(0.30 + 0.45 * (1.0 - blur_prob) + 0.18 * contrast_norm - 0.25 * exposure_penalty, 0.08, 0.95))
        face_prob = float(np.clip(0.45 + 0.35 * subject_focus - 0.20 * blur_prob, 0.15, 0.96))
        near_prob = float(np.clip(0.40 + 0.40 * (1.0 - abs(aspect - 1.0) * 0.4) - 0.30 * dark_border, 0.15, 0.92))
        occlusion_prob = float(np.clip(0.10 + 1.15 * max(0.0, edge_d - 0.14) + 0.45 * dark_border, 0.05, 0.88))
        collage_prob = float(np.clip(0.06 + (0.35 if (aspect > 1.75 or aspect < 0.55) else 0.0), 0.04, 0.65))
        info_prob = float(np.clip(0.05 + 0.6 * max(0.0, edge_d - 0.20), 0.04, 0.55))

        diag_map = {
            "Subject Focus": round(subject_focus, 4),
            "Eyes": round(eyes_prob, 4),
            "Face": round(face_prob, 4),
            "Near": round(near_prob, 4),
            "Action": round(float(np.clip(0.18 + 0.25 * contrast_norm, 0.08, 0.62)), 4),
            "Accessory": round(float(np.clip(0.10 + 0.22 * (sat / 0.7), 0.05, 0.55)), 4),
            "Group": round(float(np.clip(0.12 + 0.20 * max(0.0, edge_d - 0.12), 0.06, 0.48)), 4),
            "Collage": round(collage_prob, 4),
            "Human": round(float(np.clip(0.14 + 0.18 * exposure_penalty, 0.06, 0.45)), 4),
            "Occlusion": round(occlusion_prob, 4),
            "Info": round(info_prob, 4),
            "Blur": round(blur_prob, 4),
        }

        paw = (
            28.0
            + 20.0 * subject_focus
            + 18.0 * eyes_prob
            + 12.0 * face_prob
            + 10.0 * contrast_norm
            - 16.0 * blur_prob
            - 12.0 * occlusion_prob
            - 10.0 * exposure_penalty
        )
        paw_score = round(float(np.clip(paw, 8.0, 96.0)), 1)
        emb = compute_cv_visual_embedding(bgr, dim=32)
        return paw_score, diag_map, emb, cv_metrics

    def _match_shelter_twins(
        self,
        emb: np.ndarray,
        top_k: int = 3,
        exclude_pet_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Rank top-K distinct High-Risk Shelter Twins, strictly excluding source pet (P1-3)."""
        if self.twin_embeddings is None or not self.twin_pet_ids:
            return []
        dim = self.twin_embeddings.shape[1]
        q = emb.astype(np.float32).ravel()
        if q.shape[0] != dim:
            q = q[:dim] if q.shape[0] > dim else np.pad(q, (0, dim - q.shape[0]))
        q_norm = float(np.linalg.norm(q))
        if q_norm > 1e-8:
            q = q / q_norm

        sims = self.twin_embeddings @ q
        top_idx = np.argsort(-sims)[: max(top_k * 4 + 4, 16)]
        matches: list[dict[str, Any]] = []
        seen: set[str] = set()
        excl = str(exclude_pet_id).strip() if exclude_pet_id else None

        for idx in top_idx:
            pid = self.twin_pet_ids[int(idx)]
            if excl and pid == excl:
                continue
            if pid in seen or pid not in self.pet_lookup:
                continue
            row = self.pet_lookup[pid]
            seen.add(pid)
            raw_sim = float(sims[int(idx)])
            sim_val = float(np.clip((raw_sim + 1.0) / 2.0 if raw_sim < 0 else raw_sim, 0.15, 0.99))
            prob = float(row.get("prob_long_stay", 0.5))
            matches.append(
                {
                    "pet_id": pid,
                    "name": str(row.get("Name") or "Unnamed Rescue"),
                    "type_name": str(row.get("TypeName") or "Dog"),
                    "breed_name": str(row.get("BreedName") or "Mixed Breed"),
                    "age": int(row.get("Age", 12)),
                    "state_name": str(row.get("StateName") or "Selangor"),
                    "prob_long_stay": round(prob, 4),
                    "est_monthly_care_rm": round(float(row.get("est_monthly_care_rm", 190.0)), 2),
                    "similarity_score": round(sim_val, 3),
                    "image_url": f"/api/images/{pid}",
                    "recommended_milestone_rm": 25.0,
                    "match_reason": (
                        f"Matched via {'ONNX visual embedding cosine similarity' if self.mode == 'live_ml' else 'visual coat/tone similarity'} "
                        f"with high long-stay risk ({prob * 100:.0f}%)."
                    ),
                }
            )
            if len(matches) >= top_k:
                break
        return matches

    def score_photo(
        self,
        raw_bytes: bytes,
        auto_enhance: bool = False,
        exclude_pet_id: str | None = None,
    ) -> dict[str, Any]:
        """Run vision inference, optional auto-enhance rescore, and top-3 non-self Shelter Twin matching."""
        t0 = time.perf_counter()
        pil_img, bgr = decode_uploaded_image(raw_bytes)
        paw_score, diag_map, emb, cv_metrics = self._infer_vision(bgr)
        diagnostics = format_diagnostics_list(diag_map)
        diag_features = {DIAG_COL_BY_NAME[k]: float(v) for k, v in diag_map.items() if k in DIAG_COL_BY_NAME}
        twins = self._match_shelter_twins(emb, top_k=3, exclude_pet_id=exclude_pet_id)

        enhanced_paw: float | None = None
        paw_delta: float | None = None
        enhanced_diag: list[dict[str, Any]] | None = None
        enhanced_diag_feats: dict[str, float] | None = None
        enhanced_cv: dict[str, float] | None = None
        enhanced_b64: str | None = None
        notes: list[str] = []

        if auto_enhance:
            _, enh_bgr, enhanced_b64, notes = auto_enhance_pet_image(pil_img)
            enh_paw, enh_diag_map, _, enhanced_cv = self._infer_vision(enh_bgr)
            enhanced_paw = enh_paw
            paw_delta = round(enh_paw - paw_score, 1)
            enhanced_diag = format_diagnostics_list(enh_diag_map)
            enhanced_diag_feats = {
                DIAG_COL_BY_NAME[k]: float(v) for k, v in enh_diag_map.items() if k in DIAG_COL_BY_NAME
            }

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.photo_latencies_ms.append(elapsed_ms)

        return {
            "mode": self.mode,
            "latency_ms": elapsed_ms,
            "pawpularity_score": paw_score,
            "diagnostics": diagnostics,
            "diagnostics_map": diag_map,
            "diagnostics_features": diag_features,
            "cv_metrics": cv_metrics,
            "auto_enhanced": auto_enhance,
            "enhanced_pawpularity_score": enhanced_paw,
            "pawpularity_delta": paw_delta,
            "enhanced_diagnostics": enhanced_diag,
            "enhanced_diagnostics_features": enhanced_diag_feats,
            "enhanced_cv_metrics": enhanced_cv,
            "enhanced_image_base64": enhanced_b64,
            "enhancement_notes": notes,
            "shelter_twins": twins,
        }

    # ------------------------------------------------------------------
    # Honest Measured Telemetry & Economics (Zero Fabricated ROI — P0-3 & P0-7)
    # ------------------------------------------------------------------
    def get_economics(self, sqlite_wal: bool) -> dict[str, Any]:
        # Report strictly real measured latency samples (None when no live calls recorded yet!)
        pet_arr = np.array(list(self.pet_latencies_ms), dtype=np.float64) if self.pet_latencies_ms else None
        photo_arr = np.array(list(self.photo_latencies_ms), dtype=np.float64) if self.photo_latencies_ms else None

        proc = psutil.Process()
        rss_mb = round(proc.memory_info().rss / (1024.0 * 1024.0), 1)
        uptime_s = round(time.monotonic() - self.start_time, 1)

        # Realistic cited VPS default: DigitalOcean $6/mo 1 GiB RAM / 1 vCPU droplet (noting $4/mo 512 MiB minimal tier)
        vps_monthly_usd = 6.00
        vps_min_tier_usd = 4.00
        myr_per_usd = 4.45
        payment_fee_pct = 2.5
        avg_donation_rm = 25.0
        vps_monthly_rm = round(vps_monthly_usd * myr_per_usd, 2)
        net_donation_rm = round(avg_donation_rm * (1.0 - payment_fee_pct / 100.0), 2)
        breakeven_pledges = int(math.ceil(vps_monthly_rm / max(0.01, net_donation_rm)))

        cv_metrics = self.manifest.get("cv_metrics") or {}
        gates = self.manifest.get("gates") or {}
        cpu_benchmark = self.manifest.get("cpu_benchmark") or {}

        # Explicit tri-state gate reporting (True / False / None — NEVER default to True!)
        def _tri_gate(key: str) -> bool | None:
            val = gates.get(key)
            return val if isinstance(val, bool) else None

        swapguard_passed = _tri_gate("swapguard_pass")
        counterfactual_passed = _tri_gate("counterfactual_guard_pass")
        paw_swapguard_passed = _tri_gate("pawpularity_swapguard_pass")
        rescuer_zero_leakage = _tri_gate("rescuer_zero_leakage")
        manifest_all_gates = _tri_gate("all_gates_pass")

        # Never trust manifest all_gates_pass in isolation: fail closed on any individual False gate
        ind_gates = (rescuer_zero_leakage, swapguard_passed, counterfactual_passed, paw_swapguard_passed)
        if any(g is False for g in ind_gates) or manifest_all_gates is False:
            all_gates_pass: bool | None = False
        elif all(g is True for g in ind_gates) and manifest_all_gates is True:
            all_gates_pass = True
        else:
            all_gates_pass = None

        cv_audit = {
            "status": (
                "verified_from_manifest"
                if (self.mode == "live_ml" and all_gates_pass is True)
                else ("verification_failed" if self.manifest else "awaiting_ml_release_bundle")
            ),
            "fold_scheme": "Frozen 5-Fold GroupKFold by RescuerID (0 leaked rescuers)",
            "frozen_folds_sha256": self.manifest.get("frozen_folds_sha256"),
            "pawpularity_folds_sha256": self.manifest.get("pawpularity_folds_sha256"),
            "swapguard_passed": swapguard_passed,
            "counterfactual_guard_passed": counterfactual_passed,
            "pawpularity_swapguard_passed": paw_swapguard_passed,
            "rescuer_zero_leakage": rescuer_zero_leakage,
            "all_gates_pass": all_gates_pass,
            "roc_auc": cv_metrics.get("roc_auc"),
            "pr_auc": cv_metrics.get("pr_auc"),
            "qwk": cv_metrics.get("qwk"),
            "brier": cv_metrics.get("brier"),
            "ece": cv_metrics.get("ece"),
            "immutable_roc_auc": cv_metrics.get("immutable_roc_auc"),
            "modifiable_lift_roc_auc": cv_metrics.get("modifiable_lift_roc_auc"),
            "modifiable_lift_roc_ci95": cv_metrics.get("modifiable_lift_roc_ci95"),
            "live_surrogate_roc_auc": cv_metrics.get("live_surrogate_roc_auc"),
            "pawpularity_rmse": cv_metrics.get("pawpularity_rmse"),
            "pawpularity_onnx_rmse": cv_metrics.get("pawpularity_onnx_rmse"),
            "pawpularity_pytorch_rmse": cv_metrics.get("pawpularity_pytorch_rmse"),
            "pawpularity_pearson_r": cv_metrics.get("pawpularity_pearson_r"),
            "diag_mean_auc": cv_metrics.get("diag_mean_auc"),
            "vision_eval_label": cv_metrics.get("vision_eval_label") or "5-fold CV vision evaluation",
        }

        return {
            "mode": self.mode,
            "live_ml_failure_reason": self.live_ml_failure_reason,
            "latency_ms": {
                "pet_score_p50": round(float(np.percentile(pet_arr, 50)), 2) if pet_arr is not None else None,
                "pet_score_p95": round(float(np.percentile(pet_arr, 95)), 2) if pet_arr is not None else None,
                "photo_score_p50": round(float(np.percentile(photo_arr, 50)), 2) if photo_arr is not None else None,
                "photo_score_p95": round(float(np.percentile(photo_arr, 95)), 2) if photo_arr is not None else None,
                "pet_samples": int(len(self.pet_latencies_ms)),
                "photo_samples": int(len(self.photo_latencies_ms)),
            },
            "rss_memory_mb": rss_mb,
            "bundle_mb": self.bundle_mb,
            "catalog_count": int(len(self.catalog_df)),
            "hosting_economics": {
                "vps_tier": "1 vCPU / 1 GiB RAM Linux VPS ($6/mo DigitalOcean; $4/mo 512 MiB minimal tier)",
                "vps_monthly_usd": vps_monthly_usd,
                "vps_min_tier_usd": vps_min_tier_usd,
                "myr_per_usd": myr_per_usd,
                "vps_monthly_rm": vps_monthly_rm,
                "gpu_monthly_usd": 0.0,
                "per_request_ml_cost_usd": 0.0,
                "default_assumptions": {
                    "monthly_listings": 5000,
                    "vps_monthly_usd": vps_monthly_usd,
                    "myr_per_usd": myr_per_usd,
                    "payment_fee_pct": payment_fee_pct,
                    "avg_donation_rm": avg_donation_rm,
                    "assumed_monthly_donors": 40,
                },
                "net_donation_after_fee_rm": net_donation_rm,
                "breakeven_pledges_per_month": breakeven_pledges,
                "cost_per_1000_listings_at_5k_usd": round((vps_monthly_usd / 5000.0) * 1000.0, 4),
            },
            "cv_audit": cv_audit,
            "cpu_benchmark": cpu_benchmark,
            "simpsons_paradox_note": SIMPSONS_PARADOX_NOTE,
            "sqlite_wal": sqlite_wal,
            "uptime_s": uptime_s,
        }

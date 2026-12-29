"""Feature engineering and pure-JSON TF-IDF/SVD + bilingual EN/BM text pipeline.

Zero pickle usage: all fitted vocabulary, IDF weights, SVD components, frequency maps,
and sentiment surrogates serialize cleanly to `text_pipeline.json` (< 3 MB).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from ml.config import (
    ADOPTION_DATA_DIR,
    ALL_FEATURES,
    DIAG_FEATURE_NAMES,
    IMMUTABLE_FEATURES,
    MODIFIABLE_FEATURES,
    OPENCV_FEATURE_NAMES,
    TEXT_SVD_DIM,
    TEXT_SVD_FEATURES,
)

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


def has_valid_name(name: Any) -> int:
    if name is None or (isinstance(name, float) and math.isnan(name)):
        return 0
    s = str(name).strip()
    if len(s) < 2:
        return 0
    if UNNAMED_RE.match(s):
        return 0
    return 1


def extract_text_meta(text: Any) -> dict[str, float]:
    if text is None or (isinstance(text, float) and math.isnan(text)):
        s = ""
    else:
        s = str(text)
    s_strip = s.strip()
    length = len(s_strip)
    words = s_strip.split() if s_strip else []
    n_words = len(words)
    n_lines = s_strip.count("\n") + (1 if length > 0 else 0)
    n_excl = s_strip.count("!")
    n_digits = sum(ch.isdigit() for ch in s_strip)
    n_alpha = sum(ch.isalpha() for ch in s_strip)
    n_upper = sum(ch.isupper() for ch in s_strip)
    upper_ratio = float(n_upper) / float(max(1, n_alpha))

    has_med = 1.0 if MEDICAL_RE.search(s_strip) else 0.0
    has_pers = 1.0 if PERSONALITY_RE.search(s_strip) else 0.0
    has_cta = 1.0 if CTA_RE.search(s_strip) else 0.0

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
        "desc_has_medical_clarity": has_med,
        "desc_has_personality_story": has_pers,
        "desc_has_adoption_cta": has_cta,
        "desc_sentiment_proxy": round(sent_proxy, 5),
    }


def load_sentiment_table(pet_ids: list[str], data_dir: Path = ADOPTION_DATA_DIR) -> pd.DataFrame:
    """Read Google NLP sentiment JSONs provided in petfinder-adoption-prediction/train_sentiment."""
    sent_dir = data_dir / "train_sentiment"
    scores = np.full(len(pet_ids), np.nan, dtype=np.float32)
    mags = np.full(len(pet_ids), np.nan, dtype=np.float32)
    nsents = np.full(len(pet_ids), np.nan, dtype=np.float32)

    for i, pid in enumerate(pet_ids):
        p = sent_dir / f"{pid}.json"
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            ds = data.get("documentSentiment") or {}
            scores[i] = float(ds.get("score", 0.0))
            mags[i] = float(ds.get("magnitude", 0.0))
            nsents[i] = float(len(data.get("sentences") or []))
        except Exception:
            continue

    return pd.DataFrame(
        {
            "PetID": pet_ids,
            "sent_score": scores,
            "sent_magnitude": mags,
            "sent_n_sentences": nsents,
        }
    )


def age_to_bucket(age_months: float) -> int:
    a = float(age_months)
    if a <= 3:
        return 0
    if a <= 6:
        return 1
    if a <= 12:
        return 2
    if a <= 36:
        return 3
    return 4


class PureJsonTextPipeline:
    """Fold-safe pure-JSON TF-IDF + TruncatedSVD + frequency encoders + sentiment surrogate."""

    def __init__(
        self,
        max_features: int = 3500,
        svd_dim: int = TEXT_SVD_DIM,
        seed: int = 2026,
    ) -> None:
        self.max_features = max_features
        self.svd_dim = svd_dim
        self.seed = seed

        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0, dtype=np.float32)
        self.svd_components: np.ndarray = np.zeros((svd_dim, 0), dtype=np.float32)
        self.breed1_freq: dict[str, float] = {}
        self.state_freq: dict[str, float] = {}
        self.sent_surrogate: dict[str, Any] = {}
        self.vision_medians: dict[str, float] = {}

    def fit(
        self,
        df: pd.DataFrame,
        vision_cols: list[str] | None = None,
    ) -> "PureJsonTextPipeline":
        texts = df["Description"].fillna("").astype(str).tolist()
        vec = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, 2),
            min_df=3,
            sublinear_tf=True,
            lowercase=True,
            token_pattern=r"(?u)\b[a-zA-Z0-9]{2,}\b",
            norm="l2",
        )
        X_tfidf = vec.fit_transform(texts)
        svd = TruncatedSVD(n_components=self.svd_dim, random_state=self.seed)
        X_svd = svd.fit_transform(X_tfidf).astype(np.float32)

        self.vocab = {str(k): int(v) for k, v in vec.vocabulary_.items()}
        self.idf = vec.idf_.astype(np.float32)
        self.svd_components = svd.components_.astype(np.float32)  # [svd_dim, vocab_size]

        # Fold-safe frequency maps (only fitted on train slice!)
        n = float(max(1, len(df)))
        b_counts = df["Breed1"].astype(int).value_counts()
        self.breed1_freq = {str(k): round(float(v) / n, 6) for k, v in b_counts.items()}
        s_counts = df["State"].astype(int).value_counts()
        self.state_freq = {str(k): round(float(v) / n, 6) for k, v in s_counts.items()}

        # Fit lightweight linear surrogate for live sentiment parity when Google NLP JSON is absent
        if {"sent_score", "sent_magnitude", "sent_n_sentences"}.issubset(df.columns):
            meta_rows = [extract_text_meta(t) for t in texts]
            meta_df = pd.DataFrame(meta_rows)
            X_sur = np.column_stack(
                [
                    X_svd,
                    np.log1p(meta_df["desc_len"].to_numpy(dtype=np.float32)),
                    np.log1p(meta_df["desc_word_count"].to_numpy(dtype=np.float32)),
                    meta_df["desc_sentiment_proxy"].to_numpy(dtype=np.float32),
                ]
            )
            valid = df["sent_score"].notna().to_numpy()
            if valid.sum() > 50:
                sur_dict: dict[str, Any] = {}
                for target_col, key in [
                    ("sent_score", "score"),
                    ("sent_magnitude", "mag"),
                    ("sent_n_sentences", "nsent"),
                ]:
                    y = df[target_col].to_numpy(dtype=np.float32)[valid]
                    reg = Ridge(alpha=10.0)
                    reg.fit(X_sur[valid], y)
                    sur_dict[f"{key}_coef"] = [round(float(x), 5) for x in reg.coef_]
                    sur_dict[f"{key}_intercept"] = round(float(reg.intercept_), 5)
                self.sent_surrogate = sur_dict

        # Store training medians of vision features for counterfactual baseline reference
        if vision_cols:
            for c in vision_cols:
                if c in df.columns:
                    vals = df[c].dropna()
                    if len(vals) > 0:
                        self.vision_medians[c] = round(float(vals.median()), 5)
        return self

    def _tokenize_ngrams(self, text: str) -> list[str]:
        toks = TOKEN_RE.findall(text.lower())
        if not toks:
            return []
        grams = list(toks)
        if len(toks) >= 2:
            grams.extend(f"{toks[i]} {toks[i+1]}" for i in range(len(toks) - 1))
        return grams

    def transform_text_single(self, text: str) -> tuple[np.ndarray, dict[str, float]]:
        """Fast pure-NumPy single-document TF-IDF + SVD + sentiment fallback (< 0.4 ms)."""
        meta = extract_text_meta(text)
        counts: dict[int, int] = {}
        vocab = self.vocab
        for g in self._tokenize_ngrams(text or ""):
            idx = vocab.get(g)
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1

        if not counts:
            svd_vec = np.zeros(self.svd_dim, dtype=np.float32)
        else:
            idxs = np.fromiter(counts.keys(), dtype=np.int32)
            tfs = np.fromiter(counts.values(), dtype=np.float32)
            # sublinear_tf=True -> 1 + log(tf)
            weights = (1.0 + np.log(tfs)) * self.idf[idxs]
            norm = float(np.linalg.norm(weights))
            if norm > 1e-12:
                weights /= norm
            svd_vec = (self.svd_components[:, idxs] @ weights).astype(np.float32)

        # Surrogate sentiment fallback for live serving
        if self.sent_surrogate:
            x_sur = np.concatenate(
                [
                    svd_vec,
                    np.array(
                        [
                            math.log1p(meta["desc_len"]),
                            math.log1p(meta["desc_word_count"]),
                            meta["desc_sentiment_proxy"],
                        ],
                        dtype=np.float32,
                    ),
                ]
            )
            meta["sent_score_surrogate"] = float(
                np.clip(
                    np.dot(self.sent_surrogate["score_coef"], x_sur)
                    + self.sent_surrogate["score_intercept"],
                    -1.0,
                    1.0,
                )
            )
            meta["sent_magnitude_surrogate"] = float(
                max(
                    0.0,
                    np.dot(self.sent_surrogate["mag_coef"], x_sur)
                    + self.sent_surrogate["mag_intercept"],
                )
            )
            meta["sent_n_sentences_surrogate"] = float(
                max(
                    0.0,
                    np.dot(self.sent_surrogate["nsent_coef"], x_sur)
                    + self.sent_surrogate["nsent_intercept"],
                )
            )
        else:
            meta["sent_score_surrogate"] = meta["desc_sentiment_proxy"]
            meta["sent_magnitude_surrogate"] = min(5.0, meta["desc_word_count"] / 25.0)
            meta["sent_n_sentences_surrogate"] = max(1.0, meta["desc_line_count"])
        return svd_vec, meta

    def transform_batch(self, texts: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
        n = len(texts)
        svd_mat = np.zeros((n, self.svd_dim), dtype=np.float32)
        metas: list[dict[str, float]] = []
        for i, t in enumerate(texts):
            v, m = self.transform_text_single(t)
            svd_mat[i] = v
            metas.append(m)
        return svd_mat, pd.DataFrame(metas)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "version": "1.0",
            "max_features": self.max_features,
            "svd_dim": self.svd_dim,
            "vocab": self.vocab,
            "idf": [round(float(x), 5) for x in self.idf.tolist()],
            "svd_components": [
                [round(float(v), 5) for v in row] for row in self.svd_components.tolist()
            ],
            "breed1_freq": self.breed1_freq,
            "state_freq": self.state_freq,
            "sent_surrogate": self.sent_surrogate,
            "vision_medians": self.vision_medians,
        }

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json_dict(), separators=(",", ":")), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> "PureJsonTextPipeline":
        data = json.loads(path.read_text(encoding="utf-8"))
        obj = cls(max_features=int(data["max_features"]), svd_dim=int(data["svd_dim"]))
        obj.vocab = {str(k): int(v) for k, v in data["vocab"].items()}
        obj.idf = np.asarray(data["idf"], dtype=np.float32)
        obj.svd_components = np.asarray(data["svd_components"], dtype=np.float32)
        obj.breed1_freq = {str(k): float(v) for k, v in data["breed1_freq"].items()}
        obj.state_freq = {str(k): float(v) for k, v in data["state_freq"].items()}
        obj.sent_surrogate = data.get("sent_surrogate", {})
        obj.vision_medians = data.get("vision_medians", {})
        return obj


def build_feature_frame(
    df: pd.DataFrame,
    pipeline: PureJsonTextPipeline,
    use_ground_truth_sentiment: bool = True,
) -> pd.DataFrame:
    """Build exact ALL_FEATURES DataFrame using a fitted fold/full PureJsonTextPipeline."""
    texts = df["Description"].fillna("").astype(str).tolist()
    svd_mat, text_meta = pipeline.transform_batch(texts)

    out: dict[str, Any] = {}
    # Immutable features
    out["Type"] = df["Type"].astype(np.float32).to_numpy()
    age = np.clip(df["Age"].fillna(0).astype(np.float32).to_numpy(), 0.0, 300.0)
    out["Age"] = age
    out["age_log1p"] = np.log1p(age).astype(np.float32)
    out["age_bucket"] = np.array([age_to_bucket(a) for a in age], dtype=np.float32)

    b1 = df["Breed1"].fillna(0).astype(int).to_numpy()
    b2 = df["Breed2"].fillna(0).astype(int).to_numpy()
    out["Breed1"] = b1.astype(np.float32)
    out["Breed2"] = b2.astype(np.float32)
    out["is_mixed_breed"] = ((b1 == 307) | (b2 > 0)).astype(np.float32)
    out["breed1_freq"] = np.array(
        [pipeline.breed1_freq.get(str(int(x)), 0.0) for x in b1], dtype=np.float32
    )

    out["Gender"] = df["Gender"].fillna(3).astype(np.float32).to_numpy()
    c1 = df["Color1"].fillna(0).astype(int).to_numpy()
    c2 = df["Color2"].fillna(0).astype(int).to_numpy()
    c3 = df["Color3"].fillna(0).astype(int).to_numpy()
    out["Color1"] = c1.astype(np.float32)
    out["Color2"] = c2.astype(np.float32)
    out["Color3"] = c3.astype(np.float32)
    out["num_colors"] = ((c1 > 0).astype(int) + (c2 > 0).astype(int) + (c3 > 0).astype(int)).astype(np.float32)

    out["MaturitySize"] = df["MaturitySize"].fillna(2).astype(np.float32).to_numpy()
    out["FurLength"] = df["FurLength"].fillna(1).astype(np.float32).to_numpy()
    vacc = df["Vaccinated"].fillna(3).astype(int).to_numpy()
    dew = df["Dewormed"].fillna(3).astype(int).to_numpy()
    ster = df["Sterilized"].fillna(3).astype(int).to_numpy()
    out["Vaccinated"] = vacc.astype(np.float32)
    out["Dewormed"] = dew.astype(np.float32)
    out["Sterilized"] = ster.astype(np.float32)
    out["Health"] = df["Health"].fillna(1).astype(np.float32).to_numpy()

    qty = np.clip(df["Quantity"].fillna(1).astype(np.float32).to_numpy(), 1.0, 20.0)
    out["Quantity"] = qty
    out["is_litter"] = (qty > 1).astype(np.float32)

    st = df["State"].fillna(0).astype(int).to_numpy()
    out["State"] = st.astype(np.float32)
    out["state_freq"] = np.array(
        [pipeline.state_freq.get(str(int(x)), 0.0) for x in st], dtype=np.float32
    )

    # Modifiable listing features
    photo_amt = np.clip(df["PhotoAmt"].fillna(0).astype(np.float32).to_numpy(), 0.0, 30.0)
    out["PhotoAmt"] = photo_amt
    out["has_photo"] = (photo_amt > 0).astype(np.float32)
    out["VideoAmt"] = np.clip(df["VideoAmt"].fillna(0).astype(np.float32).to_numpy(), 0.0, 10.0)
    out["has_name"] = np.array([has_valid_name(x) for x in df["Name"].tolist()], dtype=np.float32)

    fee = np.clip(df["Fee"].fillna(0).astype(np.float32).to_numpy(), 0.0, 5000.0)
    out["Fee"] = fee
    out["has_fee"] = (fee > 0).astype(np.float32)
    out["fee_log1p"] = np.log1p(fee).astype(np.float32)

    out["medical_info_unknown_count"] = (
        (vacc == 3).astype(int) + (dew == 3).astype(int) + (ster == 3).astype(int)
    ).astype(np.float32)

    for col in [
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
    ]:
        out[col] = text_meta[col].to_numpy(dtype=np.float32)

    # Sentiment JSON features (with surrogate fallback when missing or live-edited)
    if use_ground_truth_sentiment and "sent_score" in df.columns:
        out["sent_score"] = np.where(
            df["sent_score"].notna(),
            df["sent_score"].to_numpy(dtype=np.float32),
            text_meta["sent_score_surrogate"].to_numpy(dtype=np.float32),
        ).astype(np.float32)
        out["sent_magnitude"] = np.where(
            df["sent_magnitude"].notna(),
            df["sent_magnitude"].to_numpy(dtype=np.float32),
            text_meta["sent_magnitude_surrogate"].to_numpy(dtype=np.float32),
        ).astype(np.float32)
        out["sent_n_sentences"] = np.where(
            df["sent_n_sentences"].notna(),
            df["sent_n_sentences"].to_numpy(dtype=np.float32),
            text_meta["sent_n_sentences_surrogate"].to_numpy(dtype=np.float32),
        ).astype(np.float32)
    else:
        out["sent_score"] = text_meta["sent_score_surrogate"].to_numpy(dtype=np.float32)
        out["sent_magnitude"] = text_meta["sent_magnitude_surrogate"].to_numpy(dtype=np.float32)
        out["sent_n_sentences"] = text_meta["sent_n_sentences_surrogate"].to_numpy(dtype=np.float32)

    # Cross-dataset ONNX vision & OpenCV features (NaN when PhotoAmt == 0; LightGBM handles NaN natively!)
    vision_all = ["pawpularity_score"] + DIAG_FEATURE_NAMES + OPENCV_FEATURE_NAMES
    for col in vision_all:
        if col in df.columns:
            vals = df[col].to_numpy(dtype=np.float32)
            # Enforce NaN when PhotoAmt == 0 so missing photos are clean
            vals = np.where(photo_amt > 0, vals, np.nan).astype(np.float32)
            out[col] = vals
        else:
            out[col] = np.full(len(df), np.nan, dtype=np.float32)

    for j, col in enumerate(TEXT_SVD_FEATURES):
        out[col] = svd_mat[:, j]

    res = pd.DataFrame(out)
    assert list(res.columns) == ALL_FEATURES, "Feature order mismatch vs ALL_FEATURES"
    return res


def build_single_feature_vector(
    pet: dict[str, Any],
    pipeline: PureJsonTextPipeline,
) -> np.ndarray:
    """Fast single-pet feature vector builder (< 0.6 ms) matching ALL_FEATURES exact order."""
    desc = str(pet.get("Description") or pet.get("description") or "")
    svd_vec, meta = pipeline.transform_text_single(desc)

    p_type = float(pet.get("Type", 1))
    age = float(np.clip(float(pet.get("Age", 6)), 0.0, 300.0))
    b1 = int(pet.get("Breed1", 307))
    b2 = int(pet.get("Breed2", 0))
    gender = float(pet.get("Gender", 1))
    c1 = int(pet.get("Color1", 1))
    c2 = int(pet.get("Color2", 0))
    c3 = int(pet.get("Color3", 0))
    mat_size = float(pet.get("MaturitySize", 2))
    fur = float(pet.get("FurLength", 1))
    vacc = int(pet.get("Vaccinated", 3))
    dew = int(pet.get("Dewormed", 3))
    ster = int(pet.get("Sterilized", 3))
    health = float(pet.get("Health", 1))
    qty = float(np.clip(float(pet.get("Quantity", 1)), 1.0, 20.0))
    state = int(pet.get("State", 41326))

    photo_amt = float(np.clip(float(pet.get("PhotoAmt", 0)), 0.0, 30.0))
    has_photo = 1.0 if photo_amt > 0 else 0.0
    video_amt = float(np.clip(float(pet.get("VideoAmt", 0)), 0.0, 10.0))
    name_flag = float(pet["has_name"]) if "has_name" in pet and pet["has_name"] is not None else float(has_valid_name(pet.get("Name")))
    fee = float(np.clip(float(pet.get("Fee", 0)), 0.0, 5000.0))
    unk_med = (
        float(pet["medical_info_unknown_count"])
        if "medical_info_unknown_count" in pet and pet["medical_info_unknown_count"] is not None
        else float((vacc == 3) + (dew == 3) + (ster == 3))
    )

    # Allow explicit override of description quality flags in counterfactual sliders
    desc_len = float(pet.get("desc_len", meta["desc_len"]))
    desc_wc = float(pet.get("desc_word_count", meta["desc_word_count"]))
    desc_med = float(pet.get("desc_has_medical_clarity", meta["desc_has_medical_clarity"]))
    desc_pers = float(pet.get("desc_has_personality_story", meta["desc_has_personality_story"]))
    desc_cta = float(pet.get("desc_has_adoption_cta", meta["desc_has_adoption_cta"]))

    sent_score = float(pet["sent_score"]) if pet.get("sent_score") is not None and not _is_nan(pet.get("sent_score")) else meta["sent_score_surrogate"]
    sent_mag = float(pet["sent_magnitude"]) if pet.get("sent_magnitude") is not None and not _is_nan(pet.get("sent_magnitude")) else meta["sent_magnitude_surrogate"]
    sent_ns = float(pet["sent_n_sentences"]) if pet.get("sent_n_sentences") is not None and not _is_nan(pet.get("sent_n_sentences")) else meta["sent_n_sentences_surrogate"]

    vals: list[float] = [
        # Immutable (23)
        p_type,
        age,
        math.log1p(age),
        float(age_to_bucket(age)),
        float(b1),
        float(b2),
        1.0 if (b1 == 307 or b2 > 0) else 0.0,
        float(pipeline.breed1_freq.get(str(b1), 0.0)),
        gender,
        float(c1),
        float(c2),
        float(c3),
        float((c1 > 0) + (c2 > 0) + (c3 > 0)),
        mat_size,
        fur,
        float(vacc),
        float(dew),
        float(ster),
        health,
        qty,
        1.0 if qty > 1 else 0.0,
        float(state),
        float(pipeline.state_freq.get(str(state), 0.0)),
        # Modifiable listing (21)
        photo_amt,
        has_photo,
        video_amt,
        name_flag,
        fee,
        1.0 if fee > 0 else 0.0,
        math.log1p(fee),
        unk_med,
        desc_len,
        desc_wc,
        float(meta["desc_line_count"]),
        float(meta["desc_exclamation_count"]),
        float(meta["desc_digit_count"]),
        float(meta["desc_upper_ratio"]),
        desc_med,
        desc_pers,
        desc_cta,
        float(meta["desc_sentiment_proxy"]),
        sent_score,
        sent_mag,
        sent_ns,
    ]

    vision_all = ["pawpularity_score"] + DIAG_FEATURE_NAMES + OPENCV_FEATURE_NAMES
    for col in vision_all:
        if photo_amt <= 0:
            vals.append(float("nan"))
        else:
            raw = pet.get(col)
            if raw is None or _is_nan(raw):
                vals.append(float(pipeline.vision_medians.get(col, float("nan"))))
            else:
                vals.append(float(raw))

    vals.extend(float(x) for x in svd_vec.tolist())
    arr = np.array(vals, dtype=np.float32)
    assert len(arr) == len(ALL_FEATURES)
    return arr


def _is_nan(v: Any) -> bool:
    try:
        return math.isnan(float(v))
    except Exception:
        return True

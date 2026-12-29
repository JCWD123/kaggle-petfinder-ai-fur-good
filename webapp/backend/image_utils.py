"""Safe image serving, canonical OpenCV/ONNX preprocessing (parity with src/ml/vision_preprocess.py), and auto-enhance."""

from __future__ import annotations

import base64
import html
import io
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from .config import ALLOWED_PIL_FORMATS, MAX_IMAGE_PIXELS

# Guard Pillow against decompression bombs globally (P1-4)
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

PET_ID_RE = re.compile(r"^[A-Za-z0-9]{4,32}$")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

DIAGNOSTIC_META: dict[str, dict[str, Any]] = {
    "Subject Focus": {
        "positive": True,
        "good_tip": "Pet stands out clearly as the central subject.",
        "issue_tip": "Crop tighter so the pet fills at least 50% of the frame.",
    },
    "Eyes": {
        "positive": True,
        "good_tip": "Clear eye contact builds immediate donor empathy.",
        "issue_tip": "Shoot at pet eye level in soft daylight so both eyes are visible.",
    },
    "Face": {
        "positive": True,
        "good_tip": "Pet face is well-framed and expressive.",
        "issue_tip": "Avoid top-down angles; capture a clear front-facing portrait.",
    },
    "Near": {
        "positive": True,
        "good_tip": "Warm close-up framing helps donors connect.",
        "issue_tip": "Move 1-2 steps closer so the pet isn't lost in the kennel.",
    },
    "Action": {
        "positive": True,
        "good_tip": "Playful movement adds personality to the listing.",
        "issue_tip": "Optional: add a second photo showing playful personality.",
    },
    "Accessory": {
        "positive": True,
        "good_tip": "A clean bandana or collar adds warm visual contrast.",
        "issue_tip": "Optional: a bright collar/bandana helps dark-coat pets pop.",
    },
    "Group": {
        "positive": False,
        "good_tip": "Single-pet spotlight avoids donor confusion.",
        "issue_tip": "Use an individual lead portrait; put littermates in photo #2.",
    },
    "Collage": {
        "positive": False,
        "good_tip": "Clean single photo instead of cluttered collage.",
        "issue_tip": "Upload separate photos instead of a stitched collage.",
    },
    "Human": {
        "positive": False,
        "good_tip": "Uncluttered frame keeps focus on the animal.",
        "issue_tip": "Minimize distracting hands/people in the primary cover photo.",
    },
    "Occlusion": {
        "positive": False,
        "good_tip": "No cage bars or objects blocking the pet.",
        "issue_tip": "Photograph away from kennel bars or foreground clutter.",
    },
    "Info": {
        "positive": False,
        "good_tip": "Clean photograph without distracting text overlays.",
        "issue_tip": "Remove text watermarks; place adoption details in the caption.",
    },
    "Blur": {
        "positive": False,
        "good_tip": "Crisp focus and sharp fur detail.",
        "issue_tip": "Hold camera steady in brighter light or apply Auto-Enhance.",
    },
}


class UnsupportedImageFormatError(ValueError):
    """Raised when uploaded file format is not strictly JPEG, PNG, or WEBP."""


def validate_pet_id(pet_id: str) -> str:
    """Strictly validate PetID to block path traversal and injection."""
    if not pet_id or not PET_ID_RE.match(pet_id):
        raise ValueError("Invalid PetID format")
    return pet_id


def resolve_pet_image_path(data_dir: Path, pet_id: str, relpath: str | None = None) -> Path | None:
    """Resolve pet image path safely within data_dir, blocking traversal."""
    safe_id = validate_pet_id(pet_id)
    base = data_dir.resolve()
    if not base.exists():
        return None

    candidates: list[Path] = []
    if relpath:
        clean_rel = relpath.replace("\\", "/").lstrip("/")
        if ".." not in clean_rel.split("/"):
            candidates.append((base / clean_rel).resolve())

    candidates.append((base / "petfinder-adoption-prediction" / "train_images" / f"{safe_id}-1.jpg").resolve())
    candidates.append((base / "train_images" / f"{safe_id}-1.jpg").resolve())

    for cand in candidates:
        try:
            cand.relative_to(base)
        except ValueError:
            continue
        if cand.is_file():
            return cand
    return None


@lru_cache(maxsize=512)
def load_resized_jpeg(path_str: str, max_width: int = 560) -> bytes:
    """Load, orient, resize, and JPEG-compress a shelter image with LRU cache."""
    with Image.open(path_str) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        if img.width > max_width:
            ratio = max_width / float(img.width)
            new_h = max(1, int(round(img.height * ratio)))
            img = img.resize((max_width, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=84, optimize=True)
        return buf.getvalue()


def make_placeholder_svg(name: str, pet_type: int = 1, photo_amt: int = 0) -> bytes:
    """Render a warm editorial placeholder SVG when PhotoAmt == 0 or image is missing."""
    safe_name = html.escape((name or "Shelter Pet")[:28])
    species = "Dog" if int(pet_type) == 1 else "Cat"
    subtitle = "0 Photos Uploaded — High Visibility Gap" if int(photo_amt) == 0 else "Shelter Photo Unavailable"
    paw_color = "#C85A32"
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="560" height="420" viewBox="0 0 560 420" role="img" aria-label="{safe_name} placeholder">
  <rect width="560" height="420" fill="#F3EDE3"/>
  <rect x="18" y="18" width="524" height="384" rx="18" fill="#FAF7F2" stroke="#E5DDD0" stroke-width="2" stroke-dasharray="8 6"/>
  <g transform="translate(280,152)" fill="{paw_color}" opacity="0.88">
    <circle cx="-34" cy="-24" r="14"/>
    <circle cx="-11" cy="-38" r="14"/>
    <circle cx="15" cy="-38" r="14"/>
    <circle cx="36" cy="-22" r="14"/>
    <path d="M-28 6 C-28 -16, 28 -16, 28 6 C32 28, 16 38, 0 32 C-16 38, -32 28, -28 6 Z"/>
  </g>
  <rect x="176" y="218" width="208" height="28" rx="14" fill="#FBEAE4" stroke="#E8B8A6"/>
  <text x="280" y="236" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="12" font-weight="700" fill="#B83227">NEEDS FIRST PHOTO</text>
  <text x="280" y="278" text-anchor="middle" font-family="Georgia, serif" font-size="24" font-weight="700" fill="#1F2421">{safe_name}</text>
  <text x="280" y="305" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="13" fill="#57605A">{species} · {subtitle}</text>
  <text x="280" y="344" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="12" font-weight="600" fill="#1F6F54">Adding 4+ clear photos cuts long-stay risk up to 3.6×</text>
</svg>"""
    return svg.encode("utf-8")


def decode_uploaded_image(raw_bytes: bytes) -> tuple[Image.Image, np.ndarray]:
    """Validate format & pixel count BEFORE decoding pixels, returning PIL RGB and OpenCV BGR."""
    try:
        img = Image.open(io.BytesIO(raw_bytes))
    except Image.DecompressionBombError as exc:
        raise ValueError("Image pixel dimensions exceed the 25 MP safety limit.") from exc
    except Exception as exc:
        raise ValueError("Unsupported or corrupted image file. Please upload JPEG, PNG, or WEBP.") from exc

    fmt = (img.format or "").upper()
    if fmt not in ALLOWED_PIL_FORMATS:
        raise UnsupportedImageFormatError(
            f"Unsupported image format '{fmt or 'unknown'}'. Only JPEG, PNG, and WEBP are accepted."
        )

    width, height = img.size
    if width <= 0 or height <= 0 or (width * height) > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"Image dimensions ({width}x{height}) exceed the {MAX_IMAGE_PIXELS:,} pixel safety limit."
        )

    try:
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Image.DecompressionBombError as exc:
        raise ValueError("Image pixel dimensions exceed the 25 MP safety limit.") from exc
    except Exception as exc:
        raise ValueError("Corrupted image payload could not be decoded.") from exc

    # Cap working dimension to protect RAM/CPU
    max_side = 1280
    if max(img.width, img.height) > max_side:
        scale = max_side / float(max(img.width, img.height))
        img = img.resize(
            (max(1, int(img.width * scale)), max(1, int(img.height * scale))),
            Image.Resampling.LANCZOS,
        )
    rgb = np.array(img, dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return img, bgr


def preprocess_bgr_for_onnx(bgr: np.ndarray, size: int = 224) -> np.ndarray:
    """BGR uint8 -> [1, 3, 224, 224] float32 ImageNet-normalized tensor (exact parity with src/ml/vision_preprocess.py)."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    x = resized.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(x, (2, 0, 1)).astype(np.float32)
    return np.expand_dims(chw, axis=0)


def compute_cv_photo_metrics(bgr: np.ndarray) -> dict[str, float]:
    """Compute canonical OpenCV photo metrics matching src/ml/vision_preprocess.py byte-for-byte."""
    h, w = bgr.shape[:2]
    aspect_ratio = float(w) / float(max(1, h))
    scale = 256.0 / float(max(h, w))
    small = cv2.resize(
        bgr,
        (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharpness = float(np.log1p(max(0.0, lap_var)))
    brightness = float(gray.mean() / 255.0)
    contrast = float(gray.std() / 255.0)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    saturation = float(hsv[:, :, 1].mean() / 255.0)
    edges = cv2.Canny(gray, 80, 180)
    edge_density = float((edges > 0).mean())

    # Auxiliary UI/fallback signals derived from same 256px small gray image
    sh, sw = gray.shape[:2]
    ch0, ch1 = int(sh * 0.22), int(sh * 0.78)
    cw0, cw1 = int(sw * 0.22), int(sw * 0.78)
    center_gray = gray[ch0:ch1, cw0:cw1] if ch1 > ch0 and cw1 > cw0 else gray
    center_lap = float(cv2.Laplacian(center_gray, cv2.CV_64F).var())
    center_focus_ratio = float(min(3.0, center_lap / (lap_var + 1e-3)))
    border_dark_frac = float(
        np.mean(
            np.concatenate(
                [
                    gray[: max(1, sh // 10), :].ravel(),
                    gray[max(0, sh - sh // 10) :, :].ravel(),
                    gray[:, : max(1, sw // 10)].ravel(),
                    gray[:, max(0, sw - sw // 10) :].ravel(),
                ]
            )
            < 35
        )
    )

    return {
        # Exact canonical feature names & units matching src/ml/vision_preprocess.py
        "photo_cv_sharpness": round(sharpness, 5),
        "photo_cv_brightness": round(brightness, 5),
        "photo_cv_contrast": round(contrast, 5),
        "photo_cv_saturation": round(saturation, 5),
        "photo_cv_aspect_ratio": round(aspect_ratio, 5),
        "photo_cv_edge_density": round(edge_density, 5),
        # Display helpers (explicit canonical units)
        "sharpness_laplacian": round(sharpness, 3),
        "brightness_mean": round(brightness, 3),
        "contrast_rms": round(contrast, 3),
        "saturation_mean": round(saturation, 3),
        "edge_density": round(edge_density, 4),
        "aspect_ratio": round(aspect_ratio, 3),
        "center_focus_ratio": round(center_focus_ratio, 3),
        "border_dark_frac": round(border_dark_frac, 4),
        "width": float(w),
        "height": float(h),
    }


def compute_cv_visual_embedding(bgr: np.ndarray, dim: int = 32) -> np.ndarray:
    """Compute a fast, deterministic L2-normalized HSV+texture visual embedding for fallback twins."""
    small = cv2.resize(bgr, (96, 96), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [12], [0, 180]).ravel()
    s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).ravel()
    v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).ravel()
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    q = [
        float(np.mean(gray[:48, :48])) / 255.0,
        float(np.mean(gray[:48, 48:])) / 255.0,
        float(np.mean(gray[48:, :48])) / 255.0,
        float(np.mean(gray[48:, 48:])) / 255.0,
    ]
    vec = np.concatenate(
        [
            h_hist / (h_hist.sum() + 1e-6),
            s_hist / (s_hist.sum() + 1e-6),
            v_hist / (v_hist.sum() + 1e-6),
            np.array(q, dtype=np.float32),
        ]
    ).astype(np.float32)
    vec = vec[:dim]
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


def auto_enhance_pet_image(pil_img: Image.Image) -> tuple[Image.Image, np.ndarray, str, list[str]]:
    """Apply humane shelter-friendly auto-enhancement (smart crop, CLAHE exposure, warm balance, gentle sharpen)."""
    rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    notes: list[str] = []

    h, w = bgr.shape[:2]
    metrics_before = compute_cv_photo_metrics(bgr)

    aspect = w / max(1.0, float(h))
    if aspect > 1.65:
        target_w = int(h * 1.35)
        x0 = max(0, (w - target_w) // 2)
        bgr = bgr[:, x0 : x0 + target_w]
        notes.append("Center-cropped wide frame to keep the pet prominent.")
    elif aspect < 0.62:
        target_h = int(w / 0.78)
        y0 = max(0, (h - target_h) // 2)
        bgr = bgr[y0 : y0 + target_h, :]
        notes.append("Trimmed excess top/bottom margin for balanced portrait framing.")
    elif metrics_before["border_dark_frac"] > 0.28 and min(h, w) >= 160:
        mh, mw = int(h * 0.06), int(w * 0.06)
        bgr = bgr[mh : h - mh, mw : w - mw]
        notes.append("Tightened framing to reduce dark background borders.")

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    mean_l = float(np.mean(l_ch))
    if mean_l < 118.0:
        gamma = 0.78 if mean_l < 85.0 else 0.88
        lut = np.array([min(255, int(((i / 255.0) ** gamma) * 255.0)) for i in range(256)], dtype=np.uint8)
        l_ch = cv2.LUT(l_ch, lut)
        notes.append(f"Lifted low-light kennel exposure (brightness {mean_l / 255.0:.2f} -> balanced daylight).")
    elif mean_l > 185.0:
        lut = np.array([min(255, int(((i / 255.0) ** 1.15) * 255.0)) for i in range(256)], dtype=np.uint8)
        l_ch = cv2.LUT(l_ch, lut)
        notes.append("Tamed harsh highlights for softer fur detail.")

    clahe = cv2.createCLAHE(clipLimit=2.1, tileGridSize=(8, 8))
    l_ch = clahe.apply(l_ch)
    enhanced_bgr = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    notes.append("Applied local CLAHE contrast to bring out eye and coat clarity.")

    hsv = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.08, 0, 255)
    enhanced_bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    blurred = cv2.GaussianBlur(enhanced_bgr, (0, 0), sigmaX=1.2)
    enhanced_bgr = cv2.addWeighted(enhanced_bgr, 1.32, blurred, -0.32, 0)
    notes.append("Sharpened fur and eye edges with gentle unsharp masking.")

    enhanced_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
    enhanced_pil = Image.fromarray(enhanced_rgb)

    buf = io.BytesIO()
    preview = enhanced_pil.copy()
    if max(preview.width, preview.height) > 760:
        s = 760.0 / float(max(preview.width, preview.height))
        preview = preview.resize(
            (max(1, int(preview.width * s)), max(1, int(preview.height * s))),
            Image.Resampling.LANCZOS,
        )
    preview.save(buf, format="JPEG", quality=86, optimize=True)
    b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return enhanced_pil, enhanced_bgr, b64, notes


def format_diagnostics_list(diag_map: dict[str, float]) -> list[dict[str, Any]]:
    """Convert raw diagnostic probabilities into UI-ready actionable items."""
    items: list[dict[str, Any]] = []
    for name, meta in DIAGNOSTIC_META.items():
        prob = float(np.clip(diag_map.get(name, 0.0), 0.0, 1.0))
        if meta["positive"]:
            if prob >= 0.55:
                status = "good"
                tip = meta["good_tip"]
            elif prob >= 0.30:
                status = "warning"
                tip = meta["issue_tip"]
            else:
                status = "issue"
                tip = meta["issue_tip"]
        else:
            if prob <= 0.22:
                status = "good"
                tip = meta["good_tip"]
            elif prob <= 0.48:
                status = "warning"
                tip = meta["issue_tip"]
            else:
                status = "issue"
                tip = meta["issue_tip"]
        items.append(
            {
                "name": name,
                "probability": round(prob, 4),
                "status": status,
                "tip": tip,
            }
        )
    return items

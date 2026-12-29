"""Lightweight pure-OpenCV/NumPy image preprocessing and photo-quality metrics (zero PyTorch)."""

from __future__ import annotations

import cv2
import numpy as np

from ml.config import IMAGENET_MEAN, IMAGENET_STD, VISION_IMAGE_SIZE


def compute_opencv_photo_metrics(bgr: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """Fast deterministic OpenCV photo quality metrics (< 1.5 ms/img)."""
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
    return sharpness, brightness, contrast, saturation, aspect_ratio, edge_density


def preprocess_bgr_for_onnx(bgr: np.ndarray, size: int = VISION_IMAGE_SIZE) -> np.ndarray:
    """BGR uint8 -> ImageNet-normalized float32 [3, 224, 224] per MODEL_CONTRACT.md."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    x = resized.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    x = (x - mean) / std
    return np.transpose(x, (2, 0, 1)).astype(np.float32)

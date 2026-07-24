"""Blur detection using variance of Laplacian."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def analyze_blur(image: np.ndarray, threshold: float = 100.0) -> dict[str, Any]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    is_blurry = score < threshold
    quality_score = min(100.0, (score / threshold) * 100.0) if not is_blurry else max(0.0, (score / threshold) * 100.0)

    return {
        "blur_score": round(score, 2),
        "is_blurry": is_blurry,
        "quality": "Blurry" if is_blurry else "Good Quality",
        "confidence": round(quality_score, 1),
    }

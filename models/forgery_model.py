"""Forgery detection using Error Level Analysis and texture heuristics."""

from __future__ import annotations

from io import BytesIO
from typing import Any

import cv2
import numpy as np
from PIL import Image


def detect_forgery(image: np.ndarray, quality: int = 90) -> dict[str, Any]:
    ela_score, ela_map = _error_level_analysis(image, quality=quality)
    noise_score = _noise_inconsistency(image)
    edge_score = _edge_discontinuity(image)

    forgery_probability = min(
        100.0,
        ela_score * 0.5 + noise_score * 0.25 + edge_score * 0.25,
    )
    authenticity = max(0.0, 100.0 - forgery_probability)
    tampered = forgery_probability >= 35.0

    return {
        "forgery_probability": round(forgery_probability, 1),
        "authenticity_score": round(authenticity, 1),
        "confidence": round(authenticity, 1),
        "tampered": tampered,
        "status": "Tampering Detected" if tampered else "Not Detected",
        "method": "ELA + texture heuristics",
        "ela_heatmap": ela_map,
        "components": {
            "ela": round(ela_score, 1),
            "noise": round(noise_score, 1),
            "edge": round(edge_score, 1),
        },
    }


def _error_level_analysis(image: np.ndarray, quality: int = 90) -> tuple[float, np.ndarray]:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_original = Image.fromarray(rgb)

    buffer = BytesIO()
    pil_original.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    recompressed = Image.open(buffer).convert("RGB")

    original = np.array(pil_original).astype(np.float32)
    resaved = np.array(recompressed).astype(np.float32)
    diff = np.abs(original - resaved)
    ela_map = np.mean(diff, axis=2)
    score = float(np.clip(np.mean(ela_map) * 2.5, 0, 100))
    heatmap = cv2.applyColorMap(ela_map.astype(np.uint8), cv2.COLORMAP_JET)
    return score, heatmap


def _noise_inconsistency(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    variance = float(np.var(laplacian))
    return float(np.clip(variance / 1500.0, 0, 100))


def _edge_discontinuity(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 160)
    edge_density = float(np.count_nonzero(edges)) / float(edges.size)
    return float(np.clip(edge_density * 400.0, 0, 100))

"""Signature detection using YOLOv8 with contour-based fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "signature_yolov8.pt"


def detect_signature(image: np.ndarray) -> dict[str, Any]:
    yolo_result = _detect_with_yolo(image)
    if yolo_result is not None:
        return yolo_result
    return _detect_with_contours(image)


def _detect_with_yolo(image: np.ndarray) -> dict[str, Any] | None:
    if not MODEL_PATH.exists():
        return None

    try:
        from ultralytics import YOLO
    except ImportError:
        return None

    model = YOLO(str(MODEL_PATH))
    results = model.predict(image, verbose=False)
    if not results:
        return None

    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return {
            "found": False,
            "confidence": 0.0,
            "label": "Signature",
            "method": "yolov8",
            "boxes": [],
        }

    best = max(boxes, key=lambda box: float(box.conf[0]))
    confidence = float(best.conf[0]) * 100.0
    xyxy = best.xyxy[0].tolist()

    return {
        "found": True,
        "confidence": round(confidence, 1),
        "label": "Signature",
        "method": "yolov8",
        "boxes": [xyxy],
    }


def _detect_with_contours(image: np.ndarray) -> dict[str, Any]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    roi = gray[int(height * 0.55) :, :]

    blur = cv2.GaussianBlur(roi, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    signature_contours = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < 500 or w < 30 or h < 10:
            continue
        aspect = w / float(h)
        if 1.5 <= aspect <= 12.0:
            signature_contours.append((x, y, w, h, area))

    if not signature_contours:
        return {
            "found": False,
            "confidence": 25.0,
            "label": "Signature",
            "method": "contour_fallback",
            "boxes": [],
        }

    best = max(signature_contours, key=lambda item: item[4])
    confidence = min(96.0, 55.0 + (best[4] / 5000.0) * 20.0)

    return {
        "found": True,
        "confidence": round(confidence, 1),
        "label": "Signature",
        "method": "contour_fallback",
        "boxes": [list(best[:4])],
    }

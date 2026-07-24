"""Image preprocessing pipeline for document verification."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from utils.helpers import CLEANED_DIR, ensure_dirs


def preprocess_document(
    image: np.ndarray,
    output_path: Path | None = None,
    max_width: int = 1600,
) -> tuple[np.ndarray, str]:
    """
    Clean raw document images: resize, denoise, enhance contrast, deskew.

    Returns cleaned BGR image and saved path (if output_path provided).
    """
    ensure_dirs()
    working = image.copy()

    working = _resize(working, max_width)
    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    enhanced = _enhance_contrast(denoised)
    deskewed = _deskew(enhanced)

    cleaned = cv2.cvtColor(deskewed, cv2.COLOR_GRAY2BGR)

    saved_path = ""
    if output_path is None:
        output_path = CLEANED_DIR / "latest_cleaned.png"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), cleaned)
    saved_path = str(output_path)

    return cleaned, saved_path


def _resize(image: np.ndarray, max_width: int) -> np.ndarray:
    height, width = image.shape[:2]
    if width <= max_width:
        return image
    scale = max_width / float(width)
    new_size = (max_width, int(height * scale))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def _enhance_contrast(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def _deskew(gray: np.ndarray) -> np.ndarray:
    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(binary > 0))
    if coords.size == 0:
        return gray

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    if abs(angle) < 0.5:
        return gray

    height, width = gray.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    return cv2.warpAffine(
        gray,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

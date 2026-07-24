"""Shared utilities for DocVision AI."""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO, Tuple, Union

import cv2
import numpy as np
from PIL import Image

FileInput = Union[str, Path, bytes, BinaryIO, np.ndarray]

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploaded_docs"
REPORTS_DIR = BASE_DIR / "reports_pdf"
CLEANED_DIR = BASE_DIR / "uploaded_docs" / "cleaned"


def get_project_paths() -> dict[str, Path]:
    return {
        "base": BASE_DIR,
        "uploads": UPLOAD_DIR,
        "reports": REPORTS_DIR,
        "cleaned": CLEANED_DIR,
    }


def ensure_dirs() -> None:
    for path in (UPLOAD_DIR, REPORTS_DIR, CLEANED_DIR):
        path.mkdir(parents=True, exist_ok=True)


def format_score(value: float) -> str:
    return f"{max(0.0, min(100.0, value)):.1f}%"


def save_uploaded_file(uploaded_file, prefix: str = "doc") -> Path:
    ensure_dirs()
    suffix = Path(uploaded_file.name).suffix.lower() or ".jpg"
    file_id = getattr(uploaded_file, "file_id", uploaded_file.name.replace("/", "_"))
    destination = UPLOAD_DIR / f"{prefix}_{file_id}{suffix}"
    with open(destination, "wb") as handle:
        handle.write(uploaded_file.getbuffer())
    return destination


def _read_bytes(source: FileInput) -> bytes:
    if isinstance(source, np.ndarray):
        success, encoded = cv2.imencode(".png", source)
        if not success:
            raise ValueError("Unable to encode numpy image.")
        return encoded.tobytes()
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()
    if isinstance(source, bytes):
        return source
    if hasattr(source, "read"):
        return source.read()
    raise TypeError(f"Unsupported input type: {type(source)!r}")


def load_document_image(source: FileInput) -> Tuple[np.ndarray, str]:
    """Load jpg/png/jpeg directly; convert first page of PDF to image."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() == ".pdf":
            return _pdf_to_image(path), str(path)
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Unable to read image: {path}")
        return image, str(path)

    raw = _read_bytes(source)
    if raw[:4] == b"%PDF":
        return _pdf_to_image(raw), "uploaded.pdf"

    array = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unable to decode uploaded image.")
    return image, "uploaded_image"


def load_image(source: FileInput) -> np.ndarray:
    image, _ = load_document_image(source)
    return image


def _pdf_to_image(source: Union[Path, bytes]) -> np.ndarray:
    try:
        from pdf2image import convert_from_bytes, convert_from_path
    except ImportError as exc:
        raise ImportError("pdf2image is required for PDF uploads.") from exc

    if isinstance(source, Path):
        pages = convert_from_path(str(source), first_page=1, last_page=1)
    else:
        pages = convert_from_bytes(source, first_page=1, last_page=1)

    if not pages:
        raise ValueError("PDF contains no pages.")

    pil_image = pages[0].convert("RGB")
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def pil_from_bgr(image: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)

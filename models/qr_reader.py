"""QR code extraction and OCR cross-validation."""

from __future__ import annotations

import re
from typing import Any

import cv2
import numpy as np

try:
    from pyzbar.pyzbar import decode as pyzbar_decode
except ImportError:  # pragma: no cover
    pyzbar_decode = None


def extract_qr_data(image: np.ndarray, ocr_fields: dict[str, Any] | None = None) -> dict[str, Any]:
    ocr_fields = ocr_fields or {}
    decoded_items = _decode_qr(image)
    payload = decoded_items[0]["data"] if decoded_items else ""
    parsed = _parse_payload(payload)

    matched, warnings = _compare_with_ocr(parsed, payload, ocr_fields)

    return {
        "found": bool(decoded_items),
        "count": len(decoded_items),
        "raw_data": payload,
        "parsed": parsed,
        "matched": matched,
        "warnings": warnings,
        "confidence": 100.0 if matched else (70.0 if decoded_items else 50.0),
        "items": decoded_items,
    }


def _decode_qr(image: np.ndarray) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []

    if pyzbar_decode is not None:
        for item in pyzbar_decode(image):
            results.append(
                {
                    "type": item.type,
                    "data": item.data.decode("utf-8", errors="ignore"),
                }
            )

    if not results:
        detector = cv2.QRCodeDetector()
        data, _, _ = detector.detectAndDecode(image)
        if data:
            results.append({"type": "QRCODE", "data": data})

    return results


def _parse_payload(payload: str) -> dict[str, str]:
    if not payload:
        return {}

    parsed: dict[str, str] = {"raw": payload}
    uid_match = re.search(r"\b\d{12}\b", payload)
    if uid_match:
        parsed["uid"] = uid_match.group(0)

    if "http" in payload.lower():
        parsed["verification_link"] = payload.strip()

    for key in ("name", "dob", "address"):
        match = re.search(rf"{key}[=:\s]+([^;|]+)", payload, flags=re.IGNORECASE)
        if match:
            parsed[key] = match.group(1).strip()

    return parsed


def _compare_with_ocr(
    parsed: dict[str, str],
    payload: str,
    ocr_fields: dict[str, Any],
) -> tuple[bool, list[str]]:
    if not payload:
        return True, []

    warnings: list[str] = []
    ocr_id = str(ocr_fields.get("id", "")).replace(" ", "")
    qr_id = parsed.get("uid", "").replace(" ", "")

    if ocr_id and qr_id and ocr_id != qr_id:
        warnings.append("QR UID does not match OCR document number.")

    ocr_name = str(ocr_fields.get("name", "")).lower()
    qr_name = str(parsed.get("name", "")).lower()
    if ocr_name and qr_name and ocr_name not in qr_name and qr_name not in ocr_name:
        warnings.append("QR name does not match OCR name.")

    matched = len(warnings) == 0
    return matched, warnings

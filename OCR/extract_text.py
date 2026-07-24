"""OCR module using EasyOCR to extract structured document fields."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import easyocr
import numpy as np

DATE_PATTERN = re.compile(
    r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})\b"
)
ID_PATTERN = re.compile(r"\b[A-Z0-9]{8,16}\b")
PAN_PATTERN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
AADHAAR_PATTERN = re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")


@lru_cache(maxsize=1)
def _get_reader() -> easyocr.Reader:
    return easyocr.Reader(["en"], gpu=False)


def extract_document_fields(image: np.ndarray) -> dict[str, Any]:
    reader = _get_reader()
    results = reader.readtext(image, paragraph=True)
    full_text = "\n".join([text for _, text, _ in results])
    lines = [line.strip() for line in full_text.splitlines() if line.strip()]

    fields = {
        "name": _extract_name(lines, full_text),
        "dob": _extract_dob(full_text),
        "address": _extract_address(lines),
        "id": _extract_document_number(full_text),
        "expiry_date": _extract_expiry(full_text),
        "gender": _extract_gender(full_text),
        "raw_text": full_text,
        "confidence": _estimate_confidence(results),
    }
    return fields


def _estimate_confidence(results: list) -> float:
    if not results:
        return 0.0
    scores = [float(conf) for _, _, conf in results]
    return round(min(100.0, (sum(scores) / len(scores)) * 100), 1)


def _extract_name(lines: list[str], full_text: str) -> str:
    for line in lines[:8]:
        lower = line.lower()
        if any(key in lower for key in ("name", "नाम")):
            cleaned = re.sub(r"(?i)name\s*:?", "", line).strip(" :-")
            if cleaned:
                return cleaned.title()
    candidates = [line for line in lines if line.isupper() and 3 < len(line) < 40]
    return candidates[0].title() if candidates else ""


def _extract_dob(text: str) -> str:
    for match in DATE_PATTERN.finditer(text):
        snippet = match.group(1)
        if "expiry" not in text[max(0, match.start() - 20) : match.start()].lower():
            return snippet
    return ""


def _extract_expiry(text: str) -> str:
    lower = text.lower()
    idx = lower.find("expiry")
    if idx == -1:
        idx = lower.find("valid")
    if idx != -1:
        tail = text[idx : idx + 40]
        match = DATE_PATTERN.search(tail)
        if match:
            return match.group(1)
    return ""


def _extract_address(lines: list[str]) -> str:
    address_lines = []
    capture = False
    for line in lines:
        lower = line.lower()
        if "address" in lower or "addr" in lower:
            capture = True
            cleaned = re.sub(r"(?i)address\s*:?", "", line).strip(" :-")
            if cleaned:
                address_lines.append(cleaned)
            continue
        if capture:
            if any(key in lower for key in ("dob", "gender", "signature", "uid")):
                break
            address_lines.append(line)
    return ", ".join(address_lines[:4])


def _extract_document_number(text: str) -> str:
    for pattern in (PAN_PATTERN, AADHAAR_PATTERN, ID_PATTERN):
        match = pattern.search(text.upper().replace(" ", ""))
        if match:
            return match.group(0)
    return ""


def _extract_gender(text: str) -> str:
    upper = text.upper()
    if " MALE" in upper and " FEMALE" not in upper:
        return "Male"
    if " FEMALE" in upper:
        return "Female"
    if re.search(r"\bM\b", upper):
        return "Male"
    if re.search(r"\bF\b", upper):
        return "Female"
    return ""

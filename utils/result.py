"""Lightweight verification result types (no ML imports)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class VerificationResult:
    document_type: str
    overall_score: float
    status: str
    module_scores: dict[str, float]
    details: dict[str, Any] = field(default_factory=dict)
    cleaned_image_path: str = ""

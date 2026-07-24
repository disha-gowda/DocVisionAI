"""Central verification engine combining all module outputs."""

from __future__ import annotations

from typing import Any

import numpy as np

from utils.result import VerificationResult

WEIGHTS = {
    "ocr": 0.20,
    "face": 0.20,
    "forgery": 0.20,
    "blur": 0.10,
    "qr": 0.15,
    "signature": 0.15,
}


def run_verification(
    document_image: np.ndarray,
    selfie_image: np.ndarray | None = None,
) -> VerificationResult:
    from models.blur_detector import analyze_blur
    from models.classifier import classify_document
    from models.face_match import compare_faces
    from models.forgery_model import detect_forgery
    from models.qr_reader import extract_qr_data
    from models.signature_detector import detect_signature
    from OCR.extract_text import extract_document_fields
    from preprocessing.image_cleaning import preprocess_document

    cleaned, cleaned_path = preprocess_document(document_image)

    ocr = extract_document_fields(cleaned)
    classification = classify_document(cleaned, ocr.get("raw_text", ""))
    blur = analyze_blur(cleaned)
    qr = extract_qr_data(cleaned, ocr)
    signature = detect_signature(cleaned)
    forgery = detect_forgery(cleaned)

    face: dict[str, Any]
    if selfie_image is not None:
        face = compare_faces(cleaned, selfie_image)
    else:
        face = {
            "matched": False,
            "similarity": 0.0,
            "confidence": 0.0,
            "message": "Selfie not provided",
        }

    module_scores = {
        "ocr": float(ocr.get("confidence", 0.0)),
        "face": float(face.get("confidence", 0.0)) if selfie_image is not None else 50.0,
        "forgery": float(forgery.get("confidence", 0.0)),
        "blur": float(blur.get("confidence", 0.0)),
        "qr": float(qr.get("confidence", 0.0)),
        "signature": float(signature.get("confidence", 0.0)) if signature.get("found") else 30.0,
    }

    overall = sum(module_scores[key] * WEIGHTS[key] for key in WEIGHTS)
    status = _determine_status(overall, blur, forgery, face, selfie_image is not None)

    details = {
        "ocr": ocr,
        "classification": classification,
        "blur": blur,
        "qr": qr,
        "signature": signature,
        "forgery": forgery,
        "face": face,
    }

    return VerificationResult(
        document_type=classification["document_type"],
        overall_score=round(overall, 1),
        status=status,
        module_scores=module_scores,
        details=details,
        cleaned_image_path=cleaned_path,
    )


def _determine_status(
    overall: float,
    blur: dict[str, Any],
    forgery: dict[str, Any],
    face: dict[str, Any],
    has_selfie: bool,
) -> str:
    if forgery.get("tampered"):
        return "Rejected"
    if blur.get("is_blurry"):
        return "Manual Review Required"
    if has_selfie and not face.get("matched") and face.get("confidence", 0) < 40:
        return "Manual Review Required"
    if overall >= 85:
        return "Verified"
    if overall >= 65:
        return "Manual Review Required"
    return "Rejected"

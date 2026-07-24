"""Face detection and selfie-to-ID photo matching."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _load_face_recognition():
    try:
        import face_recognition
        return face_recognition
    except ImportError:
        return None


def compare_faces(document_image: np.ndarray, selfie_image: np.ndarray) -> dict[str, Any]:
    face_recognition = _load_face_recognition()
    if face_recognition is None:
        return _fallback_compare(document_image, selfie_image)

    doc_rgb = cv2.cvtColor(document_image, cv2.COLOR_BGR2RGB)
    selfie_rgb = cv2.cvtColor(selfie_image, cv2.COLOR_BGR2RGB)

    doc_locations = face_recognition.face_locations(doc_rgb)
    selfie_locations = face_recognition.face_locations(selfie_rgb)

    if not doc_locations:
        return _empty_result("No face detected on the ID document.")
    if not selfie_locations:
        return _empty_result("No face detected in the selfie.")

    doc_encoding = face_recognition.face_encodings(doc_rgb, doc_locations)[0]
    selfie_encoding = face_recognition.face_encodings(selfie_rgb, selfie_locations)[0]

    distance = float(face_recognition.face_distance([doc_encoding], selfie_encoding)[0])
    similarity = max(0.0, (1.0 - distance) * 100.0)
    matched = similarity >= 60.0

    return {
        "matched": matched,
        "similarity": round(similarity, 1),
        "distance": round(distance, 4),
        "confidence": round(similarity, 1),
        "message": "Matched" if matched else "Face mismatch detected",
        "faces_on_document": len(doc_locations),
        "faces_on_selfie": len(selfie_locations),
    }


def _empty_result(message: str) -> dict[str, Any]:
    return {
        "matched": False,
        "similarity": 0.0,
        "distance": 1.0,
        "confidence": 0.0,
        "message": message,
        "faces_on_document": 0,
        "faces_on_selfie": 0,
    }


def _fallback_compare(document_image: np.ndarray, selfie_image: np.ndarray) -> dict[str, Any]:
    """OpenCV Haar fallback when face_recognition is unavailable."""
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    doc_gray = cv2.cvtColor(document_image, cv2.COLOR_BGR2GRAY)
    selfie_gray = cv2.cvtColor(selfie_image, cv2.COLOR_BGR2GRAY)

    doc_faces = cascade.detectMultiScale(doc_gray, scaleFactor=1.1, minNeighbors=4)
    selfie_faces = cascade.detectMultiScale(selfie_gray, scaleFactor=1.1, minNeighbors=4)

    if len(doc_faces) == 0 or len(selfie_faces) == 0:
        return _empty_result("Face detection fallback could not locate both faces.")

    x, y, w, h = sorted(doc_faces, key=lambda f: f[2] * f[3], reverse=True)[0]
    sx, sy, sw, sh = sorted(selfie_faces, key=lambda f: f[2] * f[3], reverse=True)[0]

    doc_face = cv2.resize(doc_gray[y : y + h, x : x + w], (128, 128))
    selfie_face = cv2.resize(selfie_gray[sy : sy + sh, sx : sx + sw], (128, 128))

    diff = cv2.absdiff(doc_face, selfie_face)
    mse = float(np.mean(diff ** 2))
    similarity = max(0.0, 100.0 - (mse / 255.0) * 100.0)
    matched = similarity >= 45.0

    return {
        "matched": matched,
        "similarity": round(similarity, 1),
        "distance": round(mse, 4),
        "confidence": round(similarity, 1),
        "message": "Approximate match (fallback mode)" if matched else "Likely mismatch (fallback mode)",
        "faces_on_document": len(doc_faces),
        "faces_on_selfie": len(selfie_faces),
    }

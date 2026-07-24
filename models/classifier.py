"""Document type classification using MobileNetV3 with OCR keyword fallback."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models, transforms

DOCUMENT_CLASSES = [
    "Passport",
    "PAN Card",
    "Driving License",
    "Aadhaar",
    "Voter ID",
    "Other",
]

KEYWORD_MAP = {
    "Passport": ("passport", "republic of india", "nationality"),
    "PAN Card": ("income tax", "permanent account", "pan", "govt. of india"),
    "Driving License": ("driving licence", "driving license", "dl no", "transport"),
    "Aadhaar": ("aadhaar", "uidai", "unique identification", "government of india"),
    "Voter ID": ("election commission", "epic", "elector", "voter"),
}


class DocumentClassifier:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        self.model.eval().to(self.device)
        self.transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def classify(self, image: np.ndarray, ocr_text: str = "") -> dict[str, Any]:
        keyword_result = _classify_by_keywords(ocr_text)
        visual = self._visual_features(image)

        if keyword_result["confidence"] >= 75:
            return keyword_result

        blended_confidence = max(keyword_result["confidence"], visual["confidence"] * 0.35)
        document_type = keyword_result["document_type"]
        if document_type == "Other":
            document_type = visual["document_type"]

        return {
            "document_type": document_type,
            "confidence": round(blended_confidence, 1),
            "method": "hybrid",
            "visual_hint": visual,
        }

    def _visual_features(self, image: np.ndarray) -> dict[str, Any]:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1)[0]

        top_idx = int(torch.argmax(probs).item())
        mapped = DOCUMENT_CLASSES[top_idx % len(DOCUMENT_CLASSES)]
        confidence = float(probs[top_idx].item()) * 100
        return {"document_type": mapped, "confidence": confidence}


def classify_document(image: np.ndarray, ocr_text: str = "") -> dict[str, Any]:
    classifier = DocumentClassifier()
    return classifier.classify(image, ocr_text)


def _classify_by_keywords(text: str) -> dict[str, Any]:
    lower = text.lower()
    best_label = "Other"
    best_score = 0.0

    for label, keywords in KEYWORD_MAP.items():
        hits = sum(1 for keyword in keywords if keyword in lower)
        if hits == 0:
            continue
        score = min(98.0, 60.0 + hits * 15.0)
        if score > best_score:
            best_score = score
            best_label = label

    return {
        "document_type": best_label,
        "confidence": round(best_score, 1),
        "method": "keyword",
    }

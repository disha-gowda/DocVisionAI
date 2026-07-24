"""PDF verification report generation using ReportLab."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from utils.helpers import REPORTS_DIR, ensure_dirs
from utils.result import VerificationResult


def generate_verification_report(
    result: VerificationResult,
    applicant_name: str = "Applicant",
    output_path: Path | None = None,
) -> Path:
    ensure_dirs()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_path is None:
        output_path = REPORTS_DIR / f"verification_report_{timestamp}.pdf"

    doc = SimpleDocTemplate(str(output_path), pagesize=A4, topMargin=0.75 * inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#1f4e79"),
        spaceAfter=12,
    )
    body_style = styles["BodyText"]

    story = [
        Paragraph("Document Verification Report", title_style),
        Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", body_style),
        Paragraph(f"Applicant: {applicant_name}", body_style),
        Spacer(1, 0.25 * inch),
    ]

    summary_data = [
        ["Field", "Result"],
        ["Document Type", result.document_type],
        ["Overall Score", f"{result.overall_score}%"],
        ["Status", result.status],
        ["OCR Confidence", f"{result.module_scores.get('ocr', 0):.1f}%"],
        ["Face Match", _face_summary(result.details.get("face", {}))],
        ["Forgery", result.details.get("forgery", {}).get("status", "N/A")],
        ["Blur", result.details.get("blur", {}).get("quality", "N/A")],
        ["QR", _qr_summary(result.details.get("qr", {}))],
        ["Signature", _signature_summary(result.details.get("signature", {}))],
    ]

    table = Table(summary_data, colWidths=[2.2 * inch, 4.0 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f8fc")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend([table, Spacer(1, 0.3 * inch)])

    ocr = result.details.get("ocr", {})
    ocr_lines = [
        f"<b>Name:</b> {ocr.get('name') or 'N/A'}",
        f"<b>DOB:</b> {ocr.get('dob') or 'N/A'}",
        f"<b>Document No:</b> {ocr.get('id') or 'N/A'}",
        f"<b>Address:</b> {ocr.get('address') or 'N/A'}",
    ]
    story.append(Paragraph("Extracted OCR Fields", styles["Heading2"]))
    for line in ocr_lines:
        story.append(Paragraph(line, body_style))

    doc.build(story)
    return Path(output_path)


def _face_summary(face: dict[str, Any]) -> str:
    if not face:
        return "N/A"
    if face.get("message") == "Selfie not provided":
        return "Not provided"
    return f"{face.get('similarity', 0):.1f}% ({face.get('message', '')})"


def _qr_summary(qr: dict[str, Any]) -> str:
    if not qr.get("found"):
        return "Not found"
    return "Matched" if qr.get("matched") else "Mismatch warning"


def _signature_summary(signature: dict[str, Any]) -> str:
    if signature.get("found"):
        return f"Found ({signature.get('confidence', 0):.1f}%)"
    return "Not found"

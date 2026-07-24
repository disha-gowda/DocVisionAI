"""
DocVision AI – Intelligent Document Verification Platform
Streamlit dashboard for end-to-end document verification.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from database.database import DocumentDatabase
from utils.helpers import ensure_dirs, load_document_image, load_image
from utils.result import VerificationResult

st.set_page_config(
    page_title="DocVision AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 700;
        color: #1f4e79;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #5a6b7d;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #f8fbff 0%, #eef4fb 100%);
        border: 1px solid #d7e3f0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.5rem;
    }
    .status-verified {
        color: #0f7b3a;
        font-weight: 700;
        font-size: 1.4rem;
    }
    .status-review {
        color: #b36b00;
        font-weight: 700;
        font-size: 1.4rem;
    }
    .status-rejected {
        color: #b42318;
        font-weight: 700;
        font-size: 1.4rem;
    }
    div[data-testid="stSidebar"] {
        background-color: #f4f8fc;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def status_class(status: str) -> str:
    if status == "Verified":
        return "status-verified"
    if status == "Manual Review Required":
        return "status-review"
    return "status-rejected"


def render_module_scores(result: VerificationResult) -> None:
    cols = st.columns(3)
    labels = [
        ("OCR", result.module_scores.get("ocr", 0)),
        ("Face Match", result.module_scores.get("face", 0)),
        ("Forgery Check", result.module_scores.get("forgery", 0)),
        ("Blur Quality", result.module_scores.get("blur", 0)),
        ("QR Validation", result.module_scores.get("qr", 0)),
        ("Signature", result.module_scores.get("signature", 0)),
    ]
    for index, (label, score) in enumerate(labels):
        with cols[index % 3]:
            st.metric(label, f"{score:.1f}%")


def render_details(result: VerificationResult) -> None:
    ocr = result.details["ocr"]
    blur = result.details["blur"]
    qr = result.details["qr"]
    face = result.details["face"]
    signature = result.details["signature"]
    forgery = result.details["forgery"]

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Extracted Information")
        st.write(f"**Name:** {ocr.get('name') or '—'}")
        st.write(f"**DOB:** {ocr.get('dob') or '—'}")
        st.write(f"**Document No:** {ocr.get('id') or '—'}")
        st.write(f"**Gender:** {ocr.get('gender') or '—'}")
        st.write(f"**Address:** {ocr.get('address') or '—'}")

        st.subheader("Quality & Security")
        st.write(f"**Blur:** {blur.get('quality')} (score: {blur.get('blur_score')})")
        st.write(f"**Forgery:** {forgery.get('status')} ({forgery.get('forgery_probability')}% risk)")
        st.write(f"**QR:** {'Found' if qr.get('found') else 'Not found'}")
        if qr.get("warnings"):
            for warning in qr["warnings"]:
                st.warning(warning)

    with col2:
        st.subheader("Biometric Checks")
        st.write(f"**Face Match:** {face.get('similarity', 0):.1f}%")
        st.write(f"**Face Status:** {face.get('message', 'N/A')}")
        st.write(
            f"**Signature:** {'Found' if signature.get('found') else 'Not found'} "
            f"({signature.get('confidence', 0):.1f}%)"
        )
        st.write(f"**Detection Method:** {signature.get('method', 'N/A')}")

        if "ela_heatmap" in forgery:
            st.subheader("Forgery Heatmap (ELA)")
            st.image(forgery["ela_heatmap"], use_container_width=True, caption="Error Level Analysis")


def main() -> None:
    ensure_dirs()
    db = DocumentDatabase()

    st.markdown('<p class="main-header">DocVision AI</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Intelligent Document Verification Platform — CV + OCR + NLP + Face Match + Forgery Detection</p>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Upload & Verify")
        applicant_name = st.text_input("Applicant Name", value="Applicant")
        document_file = st.file_uploader(
            "Upload Document",
            type=["jpg", "jpeg", "png", "pdf"],
            help="Supported: Passport, Aadhaar, PAN, License, Voter ID",
        )
        selfie_file = st.file_uploader(
            "Upload Selfie",
            type=["jpg", "jpeg", "png"],
            help="Used for face matching against ID photo",
        )
        verify_clicked = st.button("Verify Document", type="primary", use_container_width=True)

        st.divider()
        st.caption("Pipeline")
        st.markdown(
            """
            1. Image preprocessing  
            2. Document classification  
            3. OCR extraction  
            4. Blur & QR checks  
            5. Face & signature detection  
            6. Forgery analysis  
            7. Weighted verification score  
            8. PDF report generation
            """
        )

    col_upload, col_selfie = st.columns(2)
    with col_upload:
        st.subheader("Document Preview")
        if document_file:
            if document_file.name.lower().endswith(".pdf"):
                st.info("PDF uploaded — first page will be used for verification.")
            else:
                st.image(document_file, use_container_width=True)
        else:
            st.info("Upload an ID document to begin.")

    with col_selfie:
        st.subheader("Selfie Preview")
        if selfie_file:
            st.image(selfie_file, use_container_width=True)
        else:
            st.info("Selfie optional but recommended for face match.")

    if verify_clicked:
        if not document_file:
            st.error("Please upload a document before verifying.")
        else:
            with st.spinner("Running AI verification pipeline... (first run may take 1–2 min to load AI models)"):
                from reports.generate_report import generate_verification_report
                from utils.verification_engine import run_verification

                doc_image, _ = load_document_image(document_file.getvalue())
                selfie_image = load_image(selfie_file.getvalue()) if selfie_file else None
                result = run_verification(doc_image, selfie_image)

                report_path = generate_verification_report(
                    result,
                    applicant_name=applicant_name or ocr_name(result),
                )
                db.save_verification(
                    name=applicant_name or ocr_name(result),
                    document_type=result.document_type,
                    verification_score=result.overall_score,
                    status=result.status,
                    report_path=str(report_path),
                )

                st.session_state["latest_result"] = result
                st.session_state["latest_report"] = str(report_path)

    if "latest_result" in st.session_state:
        result: VerificationResult = st.session_state["latest_result"]
        st.divider()
        st.subheader("Verification Results")

        top1, top2, top3 = st.columns([1.2, 1, 1])
        with top1:
            st.markdown(
                f'<div class="metric-card"><b>Document Type</b><br>{result.document_type}</div>',
                unsafe_allow_html=True,
            )
        with top2:
            st.markdown(
                f'<div class="metric-card"><b>Overall Score</b><br>{result.overall_score:.1f}%</div>',
                unsafe_allow_html=True,
            )
        with top3:
            st.markdown(
                f'<div class="metric-card"><b>Status</b><br><span class="{status_class(result.status)}">{result.status}</span></div>',
                unsafe_allow_html=True,
            )

        render_module_scores(result)
        render_details(result)

        report_path = st.session_state.get("latest_report")
        if report_path and Path(report_path).exists():
            with open(report_path, "rb") as handle:
                st.download_button(
                    label="Download Verification Report (PDF)",
                    data=handle.read(),
                    file_name=Path(report_path).name,
                    mime="application/pdf",
                    use_container_width=True,
                )

    st.divider()
    st.subheader("Recent Verifications")
    history = db.list_recent(limit=10)
    if history:
        st.dataframe(history, use_container_width=True, hide_index=True)
    else:
        st.caption("No verification history yet.")


def ocr_name(result: VerificationResult) -> str:
    return result.details.get("ocr", {}).get("name") or "Applicant"


main()

<div align="center">

# 🛡️ DocVision AI

**Intelligent Document Verification — OCR, Computer Vision, Face Match & Forgery Detection**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)

</div>

---

DocVision AI automates identity document verification from a single image or PDF and an optional selfie. It runs an 8-stage AI pipeline, computes a weighted confidence score, flags tampering via Error Level Analysis (ELA), and exports a downloadable PDF verification report.

## Pipeline

```mermaid
flowchart LR
    A[Upload ID + Selfie] --> B[Preprocess]
    B --> C[Classify & OCR]
    C --> D[Blur · QR · Signature]
    C --> E[Face Match & ELA Forgery]
    D --> F[Weighted Score]
    E --> F
    F --> G[PDF Report + SQLite Log]
```

## Key Features

- **Multi-format ID support** — Passport, Aadhaar, PAN, Driving License, and Voter ID (`JPG`, `PNG`, `PDF`).
- **Structured OCR extraction** — Name, DOB, document number, gender, and address via EasyOCR.
- **Biometric & authenticity checks** — Face matching against an optional selfie (`face-recognition`), QR validation (`pyzbar`), signature detection (`ultralytics`), blur scoring, and ELA forgery heatmaps.
- **Decision engine** — Weighted score (`OCR 20%` · `Face 20%` · `Forgery 20%` · `QR 15%` · `Signature 15%` · `Blur 10%`) mapping to **Verified**, **Manual Review Required**, or **Rejected**.
- **Audit trail & export** — Saves verification history in SQLite and generates downloadable PDF reports with ReportLab.

## Quick Start

```bash
git clone https://github.com/disha-gowda/DocVisionAI.git
cd DocVisionAI

python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` in your browser.  
*(The first run downloads EasyOCR / vision model weights and may take 1–2 minutes.)*

## Project Structure

```text
DocVisionAI/
├── app.py                      # Streamlit dashboard
├── OCR/extract_text.py         # EasyOCR field extraction
├── preprocessing/              # Image cleaning pipeline
├── models/                     # Classifier, blur, QR, face match, signature & ELA forgery
├── utils/verification_engine.py# Weighted scoring & status rules
├── database/database.py        # SQLite verification log
├── reports/generate_report.py  # ReportLab PDF generator
└── requirements.txt
```

## Tech Stack

`Python` · `Streamlit` · `PyTorch` · `OpenCV` · `EasyOCR` · `Ultralytics (YOLO)` · `face-recognition` · `pyzbar` · `ReportLab` · `scikit-learn` · `SQLite`


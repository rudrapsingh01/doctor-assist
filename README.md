# Doctor Assist

AI-powered diagnostic support system built during a 6-month internship at Nexossoft Technologies. Doctor Assist automates the analysis of patient medical reports — combining OCR, image analysis and text analysis behind a FastAPI backend — to support faster, more consistent clinical review.

> **Disclaimer:** This project is for clinical assistance and educational purposes only. It is not a substitute for professional medical diagnosis.

## Problem

Manual medical report review is slow, inconsistent and error-prone, especially when reports arrive as scanned images or PDFs in different formats.

## Solution

- **OCR pipeline** — extracts text from uploaded report images/PDFs using Tesseract and pdfplumber
- **Image analysis** — a TensorFlow/Keras CNN analyses medical images (`image_analysis.py`)
- **Text analysis** — spaCy/NLTK-based analysis of report text (`text_analysis.py`)
- **REST API** — FastAPI backend serving model predictions in real time
- **Structured storage** — MySQL (via SQLAlchemy) stores patients, diagnostic reports and results
- **PDF reports** — generates downloadable diagnostic report PDFs with ReportLab
- **Authentication** — JWT-based auth with bcrypt password hashing

## Tech stack

Python · FastAPI · TensorFlow/Keras · spaCy · NLTK · OpenCV · Tesseract OCR · SQLAlchemy · MySQL · ReportLab

## Project structure

```
doctor-assist/
├── main.py               # FastAPI app: API routes, DB models, PDF generation
├── image_analysis.py     # CNN-based medical image analysis
├── text_analysis.py      # NLP analysis of report text
├── train_cnn_model.py    # CNN training script
├── train_nlp_model.py    # NLP model training script
└── requirements.txt
```

Trained model files (`ai_models/`) and datasets are not included in this repository. Train them with the training scripts or place your own models at the paths referenced in the code.

## Getting started

1. Install Python 3.10+ and MySQL, and install [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) separately.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   python -c "import nltk; nltk.download('vader_lexicon'); nltk.download('punkt')"
   ```

3. Configure environment variables (see `.env.example`):

   ```bash
   SECRET_KEY=your-secret-key
   DATABASE_URL=mysql+pymysql://user:password@localhost:3306/doctor_assist
   TESSERACT_PATH=C:\Program Files\Tesseract-OCR\tesseract.exe
   ```

4. Run the API:

   ```bash
   uvicorn main:app --reload
   ```

5. Open `http://127.0.0.1:8000` in your browser.

## Author

**Rudra Pratap Singh** — MCA student at Galgotias University, Greater Noida, specialising in Computer Networking & Cybersecurity.

- GitHub: https://github.com/rudrapsingh01
- LinkedIn: https://www.linkedin.com/in/rudra01

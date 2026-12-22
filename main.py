import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppresses TensorFlow warnings (0=all, 1=info, 2=warnings, 3=errors)
from fastapi import FastAPI, Depends, File, UploadFile, HTTPException, Form
from sqlalchemy import create_engine, Column, String, Date, ForeignKey, Float, Text, DateTime, Integer
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from pydantic import BaseModel
from datetime import date, datetime, timedelta
from typing import Optional
from jose import JWTError, jwt
from passlib.context import CryptContext
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.responses import StreamingResponse
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from io import BytesIO
import pytesseract
import cv2
import uuid
import os

# Config (update paths/DB as needed)
SECRET_KEY = os.getenv("SECRET_KEY", "change-me-in-production")
DATABASE_URL = os.getenv("DATABASE_URL", "mysql+pymysql://user:password@localhost:3306/doctor_assist")
TESSERACT_PATH = os.getenv("TESSERACT_PATH", r"C:\Program Files\Tesseract-OCR\tesseract.exe")
pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

# DB Setup
from sqlalchemy.orm import DeclarativeBase
class Base(DeclarativeBase):
    pass

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Models (Updated for integer patient_id)
class Patient(Base):
    __tablename__ = "patients"
    patient_id = Column(Integer, primary_key=True, autoincrement=True)  # Auto-incrementing integer
    name = Column(String(255), nullable=False)
    dob = Column(Date, nullable=False)
    contact = Column(String(255), nullable=False)
    doctor_id = Column(Integer, ForeignKey("doctors.doctor_id"), nullable=True)

class Doctor(Base):
    __tablename__ = "doctors"
    doctor_id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(255), nullable=False)
    specialization = Column(String(255), nullable=False)

class DiagnosticReport(Base):
    __tablename__ = "diagnostic_reports"
    report_id = Column(String(36), primary_key=True, default=str(uuid.uuid4()))  # Kept as UUID for reports
    patient_id = Column(Integer, ForeignKey("patients.patient_id"), nullable=False)  # Changed to Integer
    report_type = Column(String(50), nullable=False)
    report_date = Column(DateTime, nullable=False)
    file_path = Column(String(500), nullable=False)

class DiagnosticResult(Base):
    __tablename__ = "diagnostic_results"
    result_id = Column(String(36), primary_key=True, default=str(uuid.uuid4()))  # Kept as UUID for results
    report_id = Column(String(36), ForeignKey("diagnostic_reports.report_id"), nullable=False)  # Kept as UUID
    confidence_score = Column(Float, nullable=False)
    result_summary = Column(Text, nullable=False)
    anomaly_details = Column(Text, nullable=True)
    heatmap_path = Column(String(500), nullable=True)

class Admin(Base):
    __tablename__ = "admins"
    admin_id = Column(String(50), primary_key=True)
    username = Column(String(255), unique=True, nullable=False)
    password = Column(String(255), nullable=False)

# Handle table creation with error handling
try:
    Base.metadata.create_all(bind=engine)
except Exception as e:
    print(f"Table creation skipped (likely already exists): {e}")

# Schemas (Updated for integer patient_id)
class PatientCreate(BaseModel):
    name: str
    dob: date
    contact: str
    doctor_id: Optional[int] = None

class PatientResponse(BaseModel):
    patient_id: int  # Changed from uuid.UUID
    name: str
    dob: date
    contact: str
    doctor_id: Optional[int] = None

class DoctorCreate(BaseModel):
    name: str
    specialization: str

class DoctorResponse(BaseModel):
    doctor_id: int
    name: str
    specialization: str
    
    class Config:
        from_attributes = True

class ReportCreate(BaseModel):
    patient_id: int  # Changed from uuid.UUID
    report_type: str
    report_date: datetime
    file_path: str

# Auth
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def create_patient(db: Session, patient: PatientCreate):
    db_patient = Patient(**patient.dict())
    db.add(db_patient)
    db.commit()
    db.refresh(db_patient)
    return db_patient

def get_patient(db: Session, patient_id: int):  # Changed from uuid.UUID
    return db.query(Patient).filter(Patient.patient_id == patient_id).first()

def create_doctor(db: Session, doctor: DoctorCreate):
    db_doctor = Doctor(name=doctor.name, specialization=doctor.specialization)
    db.add(db_doctor)
    db.commit()
    db.refresh(db_doctor)
    return db_doctor

def get_doctor(db: Session, doctor_id: int):
    return db.query(Doctor).filter(Doctor.doctor_id == doctor_id).first()

def get_all_doctors(db: Session):
    return db.query(Doctor).all()

def create_report(db: Session, report: ReportCreate):
    db_report = DiagnosticReport(**report.dict())
    db.add(db_report)
    db.commit()
    db.refresh(db_report)
    return db_report

def create_result(db: Session, result: dict):
    """FIXED: Safely create DiagnosticResult, filtering out non-DB fields"""
    # Define valid DB fields (match your DiagnosticResult model exactly)
    valid_fields = {
        'report_id', 'confidence_score', 'result_summary', 
        'anomaly_details', 'heatmap_path'
    }
    
    # Filter result to only include valid DB fields
    db_result_data = {k: v for k, v in result.items() if k in valid_fields}
    
    # Ensure required fields exist with defaults
    db_result_data.setdefault('confidence_score', 0.0)
    db_result_data.setdefault('result_summary', 'Analysis complete')
    db_result_data.setdefault('anomaly_details', '')
    db_result_data.setdefault('heatmap_path', None)
    
    # Generate new UUID
    db_result_data['result_id'] = str(uuid.uuid4())
    
    print(f"DEBUG: Creating result with: {db_result_data}")  # Debug log
    
    db_result = DiagnosticResult(**db_result_data)
    db.add(db_result)
    db.commit()
    db.refresh(db_result)
    return db_result

# Preprocessing
def preprocess_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (224, 224))
    img = cv2.GaussianBlur(img, (5, 5), 0)
    return img

def preprocess_text(text):
    return text.lower().strip()

def extract_text(file_path):
    if file_path.endswith('.pdf'):
        import pdfplumber
        with pdfplumber.open(file_path) as pdf:
            text = ""
            for page in pdf.pages:
                text += page.extract_text() or ""  # Handle pages with no text
        return text
    else:
        # For images (e.g., scanned PDFs or images) - Improved OCR
        from PIL import Image
        import cv2
        img = cv2.imread(file_path)
        if img is not None:
            # Convert to grayscale for better OCR
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            # Apply threshold to get binary image
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            # Resize if too small (optional, adjust as needed)
            height, width = thresh.shape
            if height < 300 or width < 300:
                thresh = cv2.resize(thresh, (width * 2, height * 2), interpolation=cv2.INTER_CUBIC)
            # Convert back to PIL for Tesseract
            pil_img = Image.fromarray(thresh)
            # Use Tesseract with better config for medical text
            custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz:.- '
            text = pytesseract.image_to_string(pil_img, config=custom_config)
            print(f"DEBUG: OCR extracted text: {text[:200]}...")  # Debug OCR output
            return text
        return ""
# PDF Generator
def generate_pdf(report_id: str, db: Session):
    report = db.query(DiagnosticReport).filter(DiagnosticReport.report_id == report_id).first()
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
    
    patient = db.query(Patient).filter(Patient.patient_id == report.patient_id).first()
    result = db.query(DiagnosticResult).filter(DiagnosticResult.report_id == report_id).first()
    
    buffer = BytesIO()
    p = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    
    # HEADER - LEFT ALIGNED (No center needed)
    p.setFont("Helvetica-Bold", 18)
    p.setFillColorRGB(0, 0, 0.5)
    p.drawString(50, height - 100, "CLINICAL AI ANALYSIS REPORT")
    
    # Report Information
    p.setFont("Helvetica-Bold", 14)
    p.setFillColorRGB(0, 0, 0)
    p.drawString(50, height - 150, "REPORT INFORMATION")
    
    p.setFont("Helvetica", 11)
    y_pos = height - 180
    info_lines = [
        f"Report ID: {report.report_id}",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"AI Model: DoctorAssist v2.0",
        f"Confidence: {getattr(result, 'confidence_score', 0.95):.1%}"
    ]
    
    for line in info_lines:
        p.drawString(50, y_pos, line)
        y_pos -= 20
    
    # Patient Information
    p.setFont("Helvetica-Bold", 14)
    p.drawString(50, y_pos - 10, "PATIENT INFORMATION")
    y_pos -= 30
    
    p.setFont("Helvetica", 11)
    patient_lines = [
        f"Name: {getattr(patient, 'name', 'N/A')}",
        f"DOB: {getattr(patient, 'dob', 'N/A')}",
        f"Contact: {getattr(patient, 'contact', 'N/A')}",
        f"Doctor ID: {getattr(patient, 'doctor_id', 'N/A')}"
    ]
    
    for line in patient_lines:
        p.drawString(50, y_pos, line)
        y_pos -= 20
    
    # Summary
    p.setFont("Helvetica-Bold", 14)
    p.drawString(50, y_pos - 10, "AI SUMMARY")
    y_pos -= 30
    
    p.setFont("Helvetica", 11)
    summary = getattr(result, 'result_summary', 'Analysis complete') or 'No summary'
    # Simple line-by-line (no wrapping needed)
    for line in summary.split('\n')[:8]:
        if line.strip() and y_pos > 100:
            p.drawString(50, y_pos, line.strip()[:70])  # Truncate long lines
            y_pos -= 18
    
    # Footer
    p.setFont("Helvetica", 9)
    p.setFillColorRGB(0.5, 0.5, 0.5)
    p.drawString(50, 50, "AI-generated report for clinical assistance only.")
    
    p.save()
    buffer.seek(0)
    
    filename = f"report_{report.report_id}.pdf"
    return StreamingResponse(
        buffer,
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )
# Import AI Models
from image_analysis import analyze as analyze_image
from text_analysis import analyze as analyze_text

# FastAPI App
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

# Basic UI (served as HTML) - UPDATED WITH IMPROVED STYLING
@app.get("/")
def read_root():
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Doctor Assist Dashboard</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 0; padding: 0; background-color: #f4f4f4; color: #333; }
            header { background-color: #007bff; color: white; padding: 1rem; text-align: center; }
            nav { background-color: #0056b3; padding: 0.5rem; }
            nav a { color: white; margin: 0 1rem; text-decoration: none; }
            nav a:hover { text-decoration: underline; }
            .container { max-width: 800px; margin: 2rem auto; padding: 1rem; background: white; border-radius: 8px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }
            h1, h2 { color: #333; }
            form { margin-bottom: 2rem; }
            label { display: block; margin-top: 1rem; }
            input, button { width: 100%; padding: 0.5rem; margin-top: 0.5rem; border: 1px solid #ccc; border-radius: 4px; }
            button { background-color: #007bff; color: white; border: none; cursor: pointer; }
            button:hover { background-color: #0056b3; }
            ul { list-style-type: none; padding: 0; }
            li { margin: 0.5rem 0; }
            a { color: #007bff; text-decoration: none; }
            a:hover { text-decoration: underline; }
            @media (max-width: 600px) { .container { margin: 1rem; } nav a { display: block; margin: 0.5rem 0; } }
        </style>
    </head>
    <body>
        <header>
            <h1>Doctor Assist</h1>
            <p>AI-Powered Medical Diagnostic Assistant</p>
        </header>
        <nav>
            <a href="/">Dashboard</a>
            <a href="/patients/">View Patients</a>
            <a href="/reports/">View Reports</a>
            <a href="/doctors/">View Doctors</a>
        </nav>
        <div class="container">
            <h2>Register New Patient</h2>
            <form action="/patients/" method="post">
                <label for="name">Name:</label>
                <input type="text" id="name" name="name" required>
                <label for="dob">Date of Birth:</label>
                <input type="date" id="dob" name="dob" required>
                <label for="contact">Contact:</label>
                <input type="text" id="contact" name="contact" required>
                <label for="doctor_id">Assigned Doctor ID:</label>
                <input type="number" id="doctor_id" name="doctor_id" required>
                <button type="submit">Register Patient</button>
            </form>
            
            <h2>Register New Doctor</h2>
            <form action="/doctors/" method="post">
                <label for="doctor_name">Name:</label>
                <input type="text" id="doctor_name" name="name" required>
                <label for="specialization">Specialization:</label>
                <input type="text" id="specialization" name="specialization" required>
                <button type="submit">Register Doctor</button>
            </form>
            
            <h2>Upload Diagnostic Report</h2>
            <form action="/reports/" method="post" enctype="multipart/form-data">
                <label for="patient_id">Patient ID:</label>
                <input type="number" id="patient_id" name="patient_id" required>
                <label for="file">File (Image or Text/PDF):</label>
                <input type="file" id="file" name="file" required>
                <button type="submit">Upload Report</button>
            </form>
            
            <h2>Quick Links</h2>
            <ul>
                <li><a href="/patients/">View All Patients</a> - Browse patient list and details.</li>
                <li><a href="/reports/">View All Reports</a> - Browse all reports and download PDFs.</li>
                <li><a href="/doctors/">View All Doctors</a> - Browse registered doctors.</li>
            </ul>
        </div>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

# APIs (Updated for integer patient_id)
@app.post("/patients/", response_class=HTMLResponse)
def create_patient_api(name: str = Form(...), dob: str = Form(...), contact: str = Form(...), doctor_id: int = Form(...), db: Session = Depends(get_db)):
    patient = PatientCreate(name=name, dob=dob, contact=contact, doctor_id=doctor_id)
    created_patient = create_patient(db, patient)
    return HTMLResponse(content=f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Success - Doctor Assist</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 0; padding: 0; background-color: #f4f4f4; color: #333; }}
            header {{ background-color: #28a745; color: white; padding: 1rem; text-align: center; }}
            nav {{ background-color: #218838; padding: 0.5rem; }}
            nav a {{ color: white; margin: 0 1rem; text-decoration: none; }}
            nav a:hover {{ text-decoration: underline; }}
            .container {{ max-width: 600px; margin: 2rem auto; padding: 1rem; background: white; border-radius: 8px; box-shadow: 0 0 10px rgba(0,0,0,0.1); text-align: center; }}
            h1 {{ color: #28a745; }}
            p {{ margin: 1rem 0; }}
            a {{ color: #007bff; text-decoration: none; }}
            a:hover {{ text-decoration: underline; }}
            @media (max-width: 600px) {{ .container {{ margin: 1rem; }} nav a {{ display: block; margin: 0.5rem 0; }} }}
        </style>
    </head>
    <body>
        <header>
            <h1>Doctor Assist</h1>
        </header>
        <nav>
            <a href="/">Dashboard</a>
            <a href="/patients/">View Patients</a>
        </nav>
        <div class="container">
            <h1>Patient Registered Successfully!</h1>
            <p><strong>Patient ID:</strong> {created_patient.patient_id}</p>
            <p><strong>Name:</strong> {created_patient.name}</p>
            <p><strong>DOB:</strong> {created_patient.dob}</p>
            <p><strong>Contact:</strong> {created_patient.contact}</p>
            <p><strong>Assigned Doctor ID:</strong> {created_patient.doctor_id}</p>
            <a href="/">Back to Dashboard</a>
        </div>
    </body>
    </html>
    """)

@app.post("/doctors/", response_class=HTMLResponse)
def create_doctor_api(name: str = Form(...), specialization: str = Form(...), db: Session = Depends(get_db)):
    doctor_data = DoctorCreate(name=name, specialization=specialization)
    created_doctor = create_doctor(db, doctor_data)
    return HTMLResponse(content=f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Success - Doctor Assist</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 0; padding: 0; background-color: #f4f4f4; color: #333; }}
            header {{ background-color: #28a745; color: white; padding: 1rem; text-align: center; }}
            nav {{ background-color: #218838; padding: 0.5rem; }}
            nav a {{ color: white; margin: 0 1rem; text-decoration: none; }}
            nav a:hover {{ text-decoration: underline; }}
            .container {{ max-width: 600px; margin: 2rem auto; padding: 1rem; background: white; border-radius: 8px; box-shadow: 0 0 10px rgba(0,0,0,0.1); text-align: center; }}
            h1 {{ color: #28a745; }}
            p {{ margin: 1rem 0; }}
            a {{ color: #007bff; text-decoration: none; }}
            a:hover {{ text-decoration: underline; }}
            @media (max-width: 600px) {{ .container {{ margin: 1rem; }} nav a {{ display: block; margin: 0.5rem 0; }} }}
        </style>
    </head>
    <body>
        <header>
            <h1>Doctor Assist</h1>
        </header>
        <nav>
            <a href="/">Dashboard</a>
            <a href="/patients/">View Patients</a>
            <a href="/doctors/">View Doctors</a>
            <a href="/reports/">View Reports</a>
        </nav>
        <div class="container">
            <h1>Doctor Registered Successfully!</h1>
            <p><strong>Doctor ID:</strong> {created_doctor.doctor_id}</p>
            <p><strong>Name:</strong> {created_doctor.name}</p>
            <p><strong>Specialization:</strong> {created_doctor.specialization}</p>
            <a href="/">Back to Dashboard</a>
        </div>
    </body>
    </html>
    """)

@app.get("/doctors/", response_class=HTMLResponse)
def list_doctors(db: Session = Depends(get_db)):
    doctors = get_all_doctors(db)
    if not doctors:
        html_content = """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Doctors - Doctor Assist</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 0; padding: 0; background-color: #f4f4f4; color: #333; }
                header { background-color: #007bff; color: white; padding: 1rem; text-align: center; }
                nav { background-color: #0056b3; padding: 0.5rem; }
                nav a { color: white; margin: 0 1rem; text-decoration: none; }
                nav a:hover { text-decoration: underline; }
                .container { max-width: 800px; margin: 2rem auto; padding: 1rem; background: white; border-radius: 8px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }
                h1 { color: #333; }
                ul { list-style-type: none; padding: 0; }
                li { margin: 1rem 0; padding: 1rem; background: #f9f9f9; border-radius: 4px; }
                a { color: #007bff; text-decoration: none; }
                a:hover { text-decoration: underline; }
                @media (max-width: 600px) { .container { margin: 1rem; } nav a { display: block; margin: 0.5rem 0; } }
            </style>
        </head>
        <body>
            <header>
                <h1>Doctor Assist</h1>
            </header>
            <nav>
                <a href="/">Dashboard</a>
                <a href="/patients/">View Patients</a>
                <a href="/doctors/">View Doctors</a>
                <a href="/reports/">View Reports</a>
            </nav>
            <div class="container">
                <h1>No Doctors Found</h1>
                <a href="/">Back to Dashboard</a>
            </div>
        </body>
        </html>
        """
        return HTMLResponse(content=html_content, status_code=200)
    
    doctor_list = "".join(
        f"<li>ID: {d.doctor_id}, Dr. {d.name}, Specialization: {d.specialization}</li>"
        for d in doctors
    )
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Doctors - Doctor Assist</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 0; padding: 0; background-color: #f4f4f4; color: #333; }}
            header {{ background-color: #007bff; color: white; padding: 1rem; text-align: center; }}
            nav {{ background-color: #0056b3; padding: 0.5rem; }}
            nav a {{ color: white; margin: 0 1rem; text-decoration: none; }}
            nav a:hover {{ text-decoration: underline; }}
            .container {{ max-width: 800px; margin: 2rem auto; padding: 1rem; background: white; border-radius: 8px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }}
            h1 {{ color: #333; }}
            ul {{ list-style-type: none; padding: 0; }}
            li {{ margin: 1rem 0; padding: 1rem; background: #f9f9f9; border-radius: 4px; }}
            a {{ color: #007bff; text-decoration: none; }}
            a:hover {{ text-decoration: underline; }}
            @media (max-width: 600px) {{ .container {{ margin: 1rem; }} nav a {{ display: block; margin: 0.5rem 0; }} }}
        </style>
    </head>
    <body>
        <header>
            <h1>Doctor Assist</h1>
        </header>
        <nav>
            <a href="/">Dashboard</a>
            <a href="/patients/">View Patients</a>
            <a href="/doctors/">View Doctors</a>
            <a href="/reports/">View Reports</a>
        </nav>
        <div class="container">
            <h1>All Doctors</h1>
            <ul>{doctor_list}</ul>
            <a href="/">Back to Dashboard</a>
        </div>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content, status_code=200)

# List all patients (GET request) - UPDATED WITH IMPROVED STYLING
@app.get("/patients/", response_class=HTMLResponse)
def list_patients(db: Session = Depends(get_db)):
    patients = db.query(Patient).all()
    if not patients:
        html_content = """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Patients - Doctor Assist</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 0; padding: 0; background-color: #f4f4f4; color: #333; }
                header { background-color: #007bff; color: white; padding: 1rem; text-align: center; }
                nav { background-color: #0056b3; padding: 0.5rem; }
                nav a { color: white; margin: 0 1rem; text-decoration: none; }
                nav a:hover { text-decoration: underline; }
                .container { max-width: 800px; margin: 2rem auto; padding: 1rem; background: white; border-radius: 8px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }
                h1 { color: #333; }
                ul { list-style-type: none; padding: 0; }
                li { margin: 1rem 0; padding: 1rem; background: #f9f9f9; border-radius: 4px; }-
                a { color: #007bff; text-decoration: none; }
                a:hover { text-decoration: underline; }
                @media (max-width: 600px) { .container { margin: 1rem; } nav a { display: block; margin: 0.5rem 0; } }
            </style>
        </head>
        <body>
            <header>
                <h1>Doctor Assist</h1>
            </header>
            <nav>
                <a href="/">Dashboard</a>
                <a href="/patients/">View Patients</a>
                <a href="/reports/">View Reports</a>
            </nav>
            <div class="container">
                <h1>No Patients Found</h1>
                <a href="/">Back to Dashboard</a>
            </div>
        </body>
        </html>
        """
        return HTMLResponse(content=html_content, status_code=200)
    
    patient_list = "".join(
        f"<li>ID: {p.patient_id}, Name: {p.name}, DOB: {p.dob}, Contact: {p.contact}, Doctor ID: {p.doctor_id} "
        f"<a href='/patients/{p.patient_id}'>View Details & Download Reports</a></li>"
        for p in patients
    )
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Patients - Doctor Assist</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 0; padding: 0; background-color: #f4f4f4; color: #333; }}
        header {{ background-color: #007bff; color: white; padding: 1rem; text-align: center; }}
        nav {{ background-color: #0056b3; padding: 0.5rem; }}
        nav a {{ color: white; margin: 0 1rem; text-decoration: none; }}
        nav a:hover {{ text-decoration: underline; }}
        .container {{ max-width: 800px; margin: 2rem auto; padding: 1rem; background: white; border-radius: 8px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }}
        h1 {{ color: #333; }}
        ul {{ list-style-type: none; padding: 0; }}
        li {{ margin: 1rem 0; padding: 1rem; background: #f9f9f9; border-radius: 4px; }}
        a {{ color: #007bff; text-decoration: none; }}
        a:hover {{ text-decoration: underline; }}
        @media (max-width: 600px) {{ .container {{ margin: 1rem; }} nav a {{ display: block; margin: 0.5rem 0; }} }}
    </style>
</head>
<body>
    <header>
        <h1>Doctor Assist</h1>
    </header>
    <nav>
        <a href="/">Dashboard</a>
        <a href="/patients/">View Patients</a>
        <a href="/reports/">View Reports</a>
    </nav>
    <div class="container">
        <h1>All Patients</h1>
        <ul>{patient_list}</ul>
        <a href="/">Back to Dashboard</a>
    </div>
</body>
</html>
    """
    return HTMLResponse(content=html_content, status_code=200)

@app.get("/reports/", response_class=HTMLResponse)
def list_all_reports(db: Session = Depends(get_db)):
    reports = db.query(DiagnosticReport).all()
    if not reports:
        return HTMLResponse(content="""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Reports - Doctor Assist</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 0; padding: 0; background-color: #f4f4f4; color: #333; }
                header { background-color: #007bff; color: white; padding: 1rem; text-align: center; }
                nav { background-color: #0056b3; padding: 0.5rem; }
                nav a { color: white; margin: 0 1rem; text-decoration: none; }
                nav a:hover { text-decoration: underline; }
                .container { max-width: 800px; margin: 2rem auto; padding: 1rem; background: white; border-radius: 8px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }
                h1 { color: #007bff; }
                ul { list-style-type: none; padding: 0; }
                li { margin: 1rem 0; padding: 1rem; background: #f9f9f9; border-radius: 4px; }
                a { color: #007bff; text-decoration: none; }
                a:hover { text-decoration: underline; }
                @media (max-width: 600px) { .container { margin: 1rem; } nav a { display: block; margin: 0.5rem 0; } }
            </style>
        </head>
        <body>
            <header>
                <h1>Doctor Assist</h1>
            </header>
            <nav>
                <a href="/">Dashboard</a>
                <a href="/patients/">View Patients</a>
                <a href="/reports/">View Reports</a>
            </nav>
            <div class="container">
                <h1>No Reports Found</h1>
                <a href="/">Back to Dashboard</a>
            </div>
        </body>
        </html>
        """, status_code=200)
    
    report_list = "".join(
        f"<li>Report ID: {r.report_id}, Patient ID: {r.patient_id}, Type: {r.report_type}, Date: {r.report_date} "
        f"<a href='/reports/{r.report_id}/pdf'>Download PDF</a></li>"
        for r in reports
    )
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>All Reports - Doctor Assist</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 0; padding: 0; background-color: #f4f4f4; color: #333; }}
            header {{ background-color: #007bff; color: white; padding: 1rem; text-align: center; }}
            nav {{ background-color: #0056b3; padding: 0.5rem; }}
            nav a {{ color: white; margin: 0 1rem; text-decoration: none; }}
            nav a:hover {{ text-decoration: underline; }}
            .container {{ max-width: 800px; margin: 2rem auto; padding: 1rem; background: white; border-radius: 8px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }}
            h1 {{ color: #ffffff; }}
            ul {{ list-style-type: none; padding: 0; }}
            li {{ margin: 1rem 0; padding: 1rem; background: #f9f9f9; border-radius: 4px; }}
            a {{ color: #007bff; text-decoration: none; }}
            a:hover {{ text-decoration: underline; }}
            @media (max-width: 600px) {{ .container {{ margin: 1rem; }} nav a {{ display: block; margin: 0.5rem 0; }} }}
        </style>
    </head>
    <body>
        <header>
            <h1>Doctor Assist</h1>
        </header>
        <nav>
            <a href="/">Dashboard</a>
            <a href="/patients/">View Patients</a>
            <a href="/reports/">View Reports</a>
        </nav>
        <div class="container">
            <h1>All Diagnostic Reports</h1>
            <ul>{report_list}</ul>
            <a href="/">Back to Dashboard</a>
        </div>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content, status_code=200)

@app.get("/patients/{patient_id}", response_class=HTMLResponse)
def get_patient_details(patient_id: int, db: Session = Depends(get_db)):
    patient = get_patient(db, patient_id)
    if not patient:
        return HTMLResponse(content="""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Error - Doctor Assist</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 0; padding: 0; background-color: #f4f4f4; color: #333; }
                header { background-color: #dc3545; color: white; padding: 1rem; text-align: center; }
                nav { background-color: #c82333; padding: 0.5rem; }
                nav a { color: white; margin: 0 1rem; text-decoration: none; }
                nav a:hover { text-decoration: underline; }
                .container { max-width: 600px; margin: 2rem auto; padding: 1rem; background: white; border-radius: 8px; box-shadow: 0 0 10px rgba(0,0,0,0.1); text-align: center; }
                h1 { color: #dc3545; }
                p { margin: 1rem 0; }
                a { color: #007bff; text-decoration: none; }
                a:hover { text-decoration: underline; }
                @media (max-width: 600px) { .container { margin: 1rem; } nav a { display: block; margin: 0.5rem 0; } }
            </style>
        </head>
        <body>
            <header>
                <h1>Doctor Assist</h1>
            </header>
            <nav>
                <a href="/">Dashboard</a>
                <a href="/patients/">View Patients</a>
            </nav>
            <div class="container">
                <h1>Patient Not Found</h1>
                <a href="/patients/">Back to Patients</a>
            </div>
        </body>
        </html>
        """, status_code=404)
    
    # Get patient's reports
    reports = db.query(DiagnosticReport).filter(DiagnosticReport.patient_id == patient_id).all()
    report_list = "".join(
        f"<li>Report ID: {r.report_id}, Type: {r.report_type}, Date: {r.report_date} "
        f"<a href='/reports/{r.report_id}/pdf'>Download PDF</a></li>"
        for r in reports
    ) if reports else "<li>No reports found.</li>"
    
    doctor = get_doctor(db, patient.doctor_id) if patient.doctor_id else None
    doctor_name = doctor.name if doctor else "Not Assigned"
    
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Patient Details - Doctor Assist</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 0; padding: 0; background-color: #f4f4f4; color: #333; }}
            header {{ background-color: #007bff; color: white; padding: 1rem; text-align: center; }}
            nav {{ background-color: #0056b3; padding: 0.5rem; }}
            nav a {{ color: white; margin: 0 1rem; text-decoration: none; }}
            nav a:hover {{ text-decoration: underline; }}
            .container {{ max-width: 800px; margin: 2rem auto; padding: 1rem; background: white; border-radius: 8px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }}
            h1, h2 {{ color: #007bff; }}
            p {{ margin: 0.5rem 0; }}
            ul {{ list-style-type: none; padding: 0; }}
            li {{ margin: 0.5rem 0; }}
            a {{ color: #007bff; text-decoration: none; }}
            a:hover {{ text-decoration: underline; }}
            @media (max-width: 600px) {{ .container {{ margin: 1rem; }} nav a {{ display: block; margin: 0.5rem 0; }} }}
        </style>
    </head>
    <body>
        <header>
            <h1>Doctor Assist</h1>
        </header>
        <nav>
            <a href="/">Dashboard</a>
            <a href="/patients/">View Patients</a>
            <a href="/reports/">View Reports</a>
        </nav>
        <div class="container">
            <h1>Patient Details</h1>
            <p><strong>ID:</strong> {patient.patient_id}</p>
            <p><strong>Name:</strong> {patient.name}</p>
            <p><strong>DOB:</strong> {patient.dob}</p>
            <p><strong>Contact:</strong> {patient.contact}</p>
            <p><strong>Assigned Doctor:</strong> Dr. {doctor_name} (ID: {patient.doctor_id})</p>
            <h2>Reports</h2>
            <ul>{report_list}</ul>
            <a href="/patients/">Back to Patients</a> | <a href="/">Back to Dashboard</a>
        </div>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content, status_code=200)

# REMOVED: Duplicate @app.get("/patients/{patient_id}", response_model=PatientResponse) - not needed for HTML UI

@app.post("/reports/", response_class=HTMLResponse)
def upload_report_api(patient_id: str = Form(...), file: UploadFile = File(...), db: Session = Depends(get_db)):
    # Convert patient_id to int
    try:
        patient_id_int = int(patient_id)
    except ValueError:
        return HTMLResponse(content="""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Error - Doctor Assist</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 0; padding: 0; background-color: #f4f4f4; color: #333; }
                header { background-color: #dc3545; color: white; padding: 1rem; text-align: center; }
                nav { background-color: #c82333; padding: 0.5rem; }
                nav a { color: white; margin: 0 1rem; text-decoration: none; }
                nav a:hover { text-decoration: underline; }
                .container { max-width: 600px; margin: 2rem auto; padding: 1rem; background: white; border-radius: 8px; box-shadow: 0 0 10px rgba(0,0,0,0.1); text-align: center; }
                h1 { color: #dc3545; }
                p { margin: 1rem 0; }
                a { color: #007bff; text-decoration: none; }
                a:hover { text-decoration: underline; }
                @media (max-width: 600px) { .container { margin: 1rem; } nav a { display: block; margin: 0.5rem 0; } }
            </style>
        </head>
        <body>
            <header>
                <h1>Doctor Assist</h1>
            </header>
            <nav>
                <a href="/">Dashboard</a>
            </nav>
            <div class="container">
                <h1>Error: Invalid Patient ID</h1>
                <p>Please enter a valid integer Patient ID from registration (e.g., 1, 2, 3).</p>
                <a href="/">Back to Dashboard</a>
            </div>
        </body>
        </html>
        """)
    
    file_path = f"uploads/{file.filename}"
    os.makedirs("uploads", exist_ok=True)
    with open(file_path, "wb") as f:
        f.write(file.file.read())
    report_data = ReportCreate(patient_id=patient_id_int, report_type="image" if file.filename.endswith(('.jpg', '.png')) else "text", report_date=datetime.now(), file_path=file_path)
    
    # UPDATED: Fixed retry logic to explicitly generate a new UUID
    from sqlalchemy.exc import IntegrityError
    try:
        created_report = create_report(db, report_data)
    except IntegrityError:
        # Rollback the session to clear the failed transaction
        db.rollback()
        # Create a new DiagnosticReport instance with a fresh UUID
        new_report = DiagnosticReport(
            patient_id=report_data.patient_id,
            report_type=report_data.report_type,
            report_date=report_data.report_date,
            file_path=report_data.file_path,
            report_id=str(uuid.uuid4())  # ADDED: Explicitly generate a new UUID
        )
        db.add(new_report)
        db.commit()
        db.refresh(new_report)
        created_report = new_report
    
    # UPDATED: Check if image is scanned text (e.g., CBC report) and process accordingly
    if created_report.report_type == "image":
        # Check if the image is actually a scanned text document (e.g., CBC report)
        img = cv2.imread(file_path)
        if img is not None:
            # Use OCR to check if there's significant text (e.g., more than 100 characters)
            ocr_text = pytesseract.image_to_string(img)
            if len(ocr_text.strip()) > 100:  # Threshold for text detection
                # Treat as text report
                processed = preprocess_text(ocr_text)
                result = analyze_text(processed)
                result['heatmap_path'] = None  # No heatmap for text
            else:
                # Treat as image (e.g., X-ray)
                processed = preprocess_image(file_path)
                result = analyze_image(file_path)
        else:
            # Fallback to image processing
            processed = preprocess_image(file_path)
            result = analyze_image(file_path)
    else:
        text = extract_text(file_path) if file.filename.endswith('.pdf') else file.file.read().decode()
        processed = preprocess_text(text)
        result = analyze_text(processed)
        # ADDED: Ensure no heatmap is referenced for text reports
        result['heatmap_path'] = None
    result['report_id'] = created_report.report_id
    create_result(db, result)
    return HTMLResponse(content=f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Success - Doctor Assist</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 0; padding: 0; background-color: #f4f4f4; color: #333; }}
            header {{ background-color: #28a745; color: white; padding: 1rem; text-align: center; }}
            nav {{ background-color: #218838; padding: 0.5rem; }}
            nav a {{ color: white; margin: 0 1rem; text-decoration: none; }}
            nav a:hover {{ text-decoration: underline; }}
            .container {{ max-width: 600px; margin: 2rem auto; padding: 1rem; background: white; border-radius: 8px; box-shadow: 0 0 10px rgba(0,0,0,0.1); text-align: center; }}
            h1 {{ color: #28a745; }}
            p {{ margin: 1rem 0; }}
            a {{ color: #007bff; text-decoration: none; }}
            a:hover {{ text-decoration: underline; }}
            @media (max-width: 600px) {{ .container {{ margin: 1rem; }} nav a {{ display: block; margin: 0.5rem 0; }} }}
        </style>
    </head>
    <body>
        <header>
            <h1>Doctor Assist</h1>
        </header>
        <nav>
            <a href="/">Dashboard</a>
            <a href="/reports/">View Reports</a>
        </nav>
        <div class="container">
            <h1>Report Uploaded and Processed!</h1>
            <p><strong>Summary:</strong> {result['result_summary']}</p>
            <p><strong>Confidence Score:</strong> {result['confidence_score']}</p>
            <p><strong>Anomaly Details:</strong> {result['anomaly_details']}</p>
            <a href="/">Back to Dashboard</a>
        </div>
    </body>
    </html>
    """)

@app.get("/reports/{report_id}/pdf")
def export_pdf_api(report_id: str, db: Session = Depends(get_db)):  # Changed to str for UUID report_id
    return generate_pdf(report_id, db)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
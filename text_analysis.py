import spacy
import nltk
import re
import os
from nltk.sentiment import SentimentIntensityAnalyzer

nltk.download('punkt')
nltk.download('vader_lexicon')

# Load SpaCy model
model_path = "ai_models/nlp_model"
if os.path.exists(model_path):
    try:
        nlp = spacy.load(model_path)
        print("Custom NLP model loaded successfully.")
    except Exception as e:
        print(f"Error loading custom model: {e}. Using default SpaCy model.")
        nlp = spacy.load("en_core_web_sm")
else:
    print("Custom NLP model not found. Using default SpaCy model. Run 'python train_nlp_model.py' to train and save a custom model.")
    nlp = spacy.load("en_core_web_sm")

# Sentiment analyzer for additional scoring
sia = SentimentIntensityAnalyzer()

MEDICAL_RANGES = {
    "Hb": {"female": (12, 16), "male": (13, 17)},
    "RBC": (4.2, 5.4),
    "WBC": (4.5, 11.0),
    "Platelets": (150, 450),
    "Glucose": (70, 100),
}

# UPDATED: More flexible regex patterns for extracting values from medical reports
def extract_values(text):
    values = {}
    # Case-insensitive, flexible patterns with alternative labels and optional units
    patterns = {
        "Hb": r"(?:Hb|Hemoglobin|HGB)\s*:\s*(\d+\.?\d*)",  # Matches "Hb: 12.5", "Hemoglobin: 12.5", "HGB: 12.5"
        "RBC": r"(?:RBC|Red Blood Cells?)\s*:\s*(\d+\.?\d*)",
        "WBC": r"(?:WBC|White Blood Cells?|Leukocytes?)\s*:\s*(\d+\.?\d*)",
        "Platelets": r"(?:Platelets?|Thrombocytes?)\s*:\s*(\d+\.?\d*)",
        "Glucose": r"(?:Glucose|Blood Sugar)\s*:\s*(\d+\.?\d*)",
        # Add more as needed
        "Creatinine": r"(?:Creatinine)\s*:\s*(\d+\.?\d*)",
        "ALT": r"(?:ALT|Alanine Aminotransferase)\s*:\s*(\d+\.?\d*)",
        "AST": r"(?:AST|Aspartate Aminotransferase)\s*:\s*(\d+\.?\d*)",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, text, re.IGNORECASE)  # Case-insensitive search
        if match:
            values[key] = float(match.group(1))
    return values

# UPDATED: Detect abnormalities, including specific entity detection if no values are extracted
def detect_abnormalities(values, text, gender="female"):
    abnormalities = []
    abnormal_entities = []
    critical = False
    severity_score = 0
    
    # Patterns to detect specific abnormal entities (e.g., "Hb is abnormal", "Glucose high")
    entity_patterns = {
        "Hb": r"(?:Hb|Hemoglobin|HGB)\s+(?:is\s+)?(?:abnormal|high|low|elevated|decreased)",
        "RBC": r"(?:RBC|Red Blood Cells?)\s+(?:is\s+)?(?:abnormal|high|low|elevated|decreased)",
        "WBC": r"(?:WBC|White Blood Cells?|Leukocytes?)\s+(?:is\s+)?(?:abnormal|high|low|elevated|decreased)",
        "Platelets": r"(?:Platelets?|Thrombocytes?)\s+(?:is\s+)?(?:abnormal|high|low|elevated|decreased)",
        "Glucose": r"(?:Glucose|Blood Sugar)\s+(?:is\s+)?(?:abnormal|high|low|elevated|decreased)",
        # Add more as needed
        "Creatinine": r"(?:Creatinine)\s+(?:is\s+)?(?:abnormal|high|low|elevated|decreased)",
        "ALT": r"(?:ALT|Alanine Aminotransferase)\s+(?:is\s+)?(?:abnormal|high|low|elevated|decreased)",
        "AST": r"(?:AST|Aspartate Aminotransferase)\s+(?:is\s+)?(?:abnormal|high|low|elevated|decreased)",
    }
    
    # Check for specific abnormal entities in text
    for entity, pattern in entity_patterns.items():
        if re.search(pattern, text, re.IGNORECASE):
            abnormal_entities.append(entity)
    
    if not values:
        if abnormal_entities:
            abnormalities.append(f"Abnormal entities mentioned: {', '.join(abnormal_entities)}.")
            critical = True  # Assume critical if specific abnormalities are mentioned
            severity_score = 0.5
        else:
            # Fallback to generic message if no specific entities found
            if re.search(r"(abnormal|not in normal range|high|low|critical|elevated|decreased)", text, re.IGNORECASE):
                abnormalities.append("Report mentions abnormalities (e.g., 'not in normal range'), but specific values could not be extracted.")
                critical = True
                severity_score = 0.5
    else:
        for key, value in values.items():
            if key in MEDICAL_RANGES:
                min_val, max_val = MEDICAL_RANGES[key][gender] if isinstance(MEDICAL_RANGES[key], dict) else MEDICAL_RANGES[key]
                if value < min_val or value > max_val:
                    deviation = abs(value - (min_val + max_val) / 2) / ((max_val - min_val) / 2)
                    severity_score += deviation
                    abnormalities.append(f"{key} is abnormal ({value} not in {min_val}-{max_val})")
                    if key == "Hb" and value < 10:
                        critical = True
    return abnormalities, critical, severity_score

def generate_summary(values, abnormalities, critical):
    summary = f"Extracted values: {values}. "
    if abnormalities:
        summary += f"Abnormalities: {', '.join(abnormalities)}. "
        if critical:
            summary += "Critical finding: Immediate medical attention required."
        else:
            summary += "Recommendations: Follow up with doctor."
    else:
        summary += "All values within normal ranges."
    return summary

# UPDATED: Added debugging and improved abnormality detection
def analyze(text, gender="female"):
    print(f"DEBUG: Processing text: {text[:200]}...")  # Print first 200 chars for debugging
    values = extract_values(text)
    print(f"DEBUG: Extracted values: {values}")  # Print extracted values
    abnormalities, critical, severity_score = detect_abnormalities(values, text, gender)
    print(f"DEBUG: Abnormalities: {abnormalities}, Critical: {critical}")  # Print abnormalities
    
    # Dynamic confidence score based on abnormalities and sentiment
    base_confidence = 0.5  # Neutral
    if values:
        base_confidence = 0.7  # Boost if values extracted
    if abnormalities:
        abnormality_factor = min(len(abnormalities) * 0.1 + severity_score * 0.2, 0.5)
        base_confidence += abnormality_factor
    if critical:
        base_confidence = min(base_confidence + 0.2, 1.0)
    
    # Optional: Use sentiment for additional nuance
    sentiment = sia.polarity_scores(text)
    if sentiment['neg'] > 0.1:
        base_confidence = min(base_confidence + 0.1, 1.0)
    
    confidence_score = round(base_confidence, 2)
    
    result_summary = generate_summary(values, abnormalities, critical)
    anomaly_details = ", ".join(abnormalities) if abnormalities else "No abnormalities"
    
    return {
        "confidence_score": confidence_score,
        "result_summary": result_summary,
        "anomaly_details": anomaly_details
    }
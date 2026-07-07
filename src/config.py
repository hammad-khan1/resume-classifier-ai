"""
Central configuration for the Resume Classifier project.
Keeping paths and constants here means the rest of the code
doesn't have hardcoded strings scattered everywhere.
"""

import os

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

RAW_CSV_PATH = os.path.join(DATA_DIR, "Resume.csv")

# Where the trained artifacts get saved after train.py runs
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
VECTORIZER_PATH = os.path.join(MODELS_DIR, "vectorizer.pkl")
LABEL_ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.pkl")
METADATA_PATH = os.path.join(MODELS_DIR, "metadata.pkl")

# --- Feature extraction settings ---
TFIDF_MAX_FEATURES = 6000
SENTENCE_TRANSFORMER_MODEL = "all-MiniLM-L6-v2"  # small, fast, runs locally offline

# --- Train/test split ---
TEST_SIZE = 0.2
RANDOM_STATE = 42

# --- Common skill keywords used for extraction & quality scoring ---
# Not exhaustive, but covers a wide spread of common resume domains.
SKILL_KEYWORDS = [
    "python", "java", "c++", "c#", "javascript", "typescript", "sql", "r",
    "flutter", "dart", "react", "node.js", "angular", "vue", "django",
    "flask", "fastapi", "spring", "html", "css", "aws", "azure", "gcp",
    "docker", "kubernetes", "git", "linux", "excel", "powerpoint", "word",
    "machine learning", "deep learning", "nlp", "computer vision",
    "data analysis", "data science", "tensorflow", "pytorch", "scikit-learn",
    "tableau", "power bi", "photoshop", "illustrator", "figma", "sketch",
    "adobe xd", "autocad", "solidworks", "salesforce", "sap", "quickbooks",
    "accounting", "auditing", "budgeting", "financial analysis", "taxation",
    "recruitment", "onboarding", "payroll", "employee relations",
    "customer service", "sales", "negotiation", "marketing", "seo",
    "content writing", "social media", "project management", "agile",
    "scrum", "leadership", "communication", "teamwork", "problem solving",
    "nursing", "patient care", "clinical", "surgery", "pharmacy",
    "teaching", "curriculum development", "classroom management",
    "cooking", "baking", "menu planning", "food safety",
    "construction management", "blueprint reading", "welding",
    "logistics", "supply chain", "inventory management",
]

# Action verbs used in resume quality scoring (strong resumes tend to
# start bullet points with these).
ACTION_VERBS = [
    "achieved", "managed", "led", "developed", "created", "designed",
    "implemented", "improved", "increased", "reduced", "built",
    "launched", "coordinated", "analyzed", "delivered", "optimized",
    "streamlined", "negotiated", "supervised", "trained", "mentored",
    "executed", "organized", "resolved", "generated", "established",
]

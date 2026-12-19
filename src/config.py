import os
from pathlib import Path
from dotenv import load_dotenv

# ==============================
# Project paths
# ==============================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
EVALUATION_DIR = DATA_DIR / "evaluation"
ASSETS_DIR = BASE_DIR / "assets"

# ==============================
# Environment variables
# ==============================

load_dotenv(BASE_DIR / ".env")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# ==============================
# Application configuration
# ==============================

APP_NAME = "DataAssist AI"
APP_VERSION = "1.0.0"
APP_DESCRIPTION = "Technical Knowledge Assistant"

# ==============================
# Chunking configuration
# ==============================

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# ==============================
# Embedding configuration
# ==============================

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# ==============================
# Vector database configuration
# ==============================

COLLECTION_NAME = "dataassist_knowledge"

# ==============================
# Retrieval configuration
# ==============================

TOP_K = 4

# ==============================
# Generation configuration
# ==============================

GEMINI_MODEL = "gemini-3.5-flash-lite"
TEMPERATURE = 0
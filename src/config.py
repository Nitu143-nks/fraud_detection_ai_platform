# src/config.py
"""
Global configuration for fraud_detection_ai_platform.
This file sets up paths, environment variables, and constants.
"""

from pathlib import Path
from dotenv import load_dotenv
import os

# --- Load environment variables from .env if available ---
load_dotenv()

# --- Project paths ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]   # repo root
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"

MODELS_DIR = PROJECT_ROOT / "models"
VDB_DIR = PROJECT_ROOT / "vectorstore"
LOGS_DIR = PROJECT_ROOT / "logs"

# Ensure all directories exist
for d in [DATA_DIR, RAW_DIR, PROCESSED_DIR, EXTERNAL_DIR, MODELS_DIR, VDB_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# --- Environment variables ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")

# --- Constants ---
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))  # rows per chunk for vectorstore

if __name__ == "__main__":
    # Quick check
    print(f"✅ Project root: {PROJECT_ROOT}")
    print(f"✅ Data dir: {DATA_DIR}")
    print(f"✅ Models dir: {MODELS_DIR}")
    print(f"✅ Vectorstore dir: {VDB_DIR}")
    print(f"✅ Logs dir: {LOGS_DIR}")
    print(f"✅ OpenAI API key loaded: {bool(OPENAI_API_KEY)}")
    print(f"✅ Ollama URL: {OLLAMA_URL}")
    print(f"✅ Chunk size: {CHUNK_SIZE}")

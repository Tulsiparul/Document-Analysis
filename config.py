"""
config.py
=========
Central configuration for the Intelligent Document Analysis & AI Question
Answering System. Everything that another module might want to tune lives
here so there is exactly one place to change behaviour.

Values can be overridden with environment variables (useful for deployment)
without touching code.
"""

import os
from pathlib import Path

# ------------------------------------------------------------------ #
# Paths
# ------------------------------------------------------------------ #
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
VECTOR_DB_DIR = DATA_DIR / "chroma_db"
SQLITE_DB_PATH = DATA_DIR / "app_history.db"
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "app.log"

for _p in (DATA_DIR, UPLOAD_DIR, VECTOR_DB_DIR, LOG_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ #
# Supported file types
# ------------------------------------------------------------------ #
SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".txt", ".csv", ".xlsx", ".xls",
    ".pptx", ".png", ".jpg", ".jpeg", ".tiff", ".bmp",
}

# ------------------------------------------------------------------ #
# Chunking
# ------------------------------------------------------------------ #
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))        # characters per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))  # overlap between chunks

# ------------------------------------------------------------------ #
# Embeddings
# ------------------------------------------------------------------ #
# Small, fast, good-quality general purpose embedding model.
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
)

# ------------------------------------------------------------------ #
# Retrieval
# ------------------------------------------------------------------ #
TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", 5))
MIN_SIMILARITY_SCORE = float(os.getenv("MIN_SIMILARITY_SCORE", 0.15))

# ------------------------------------------------------------------ #
# Answer generation (LLM)
# ------------------------------------------------------------------ #
# If an Anthropic API key is available in the environment, the QA engine
# uses Claude to synthesize a grounded answer from the retrieved chunks.
# If not, it falls back to a purely extractive answer (no external calls,
# no hallucination risk, works fully offline).
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
USE_LLM_ANSWERS = bool(ANTHROPIC_API_KEY)

# ------------------------------------------------------------------ #
# OCR
# ------------------------------------------------------------------ #
OCR_LANGUAGE = os.getenv("OCR_LANGUAGE", "eng")
# DPI used to rasterize scanned PDF pages before OCR
OCR_PDF_DPI = int(os.getenv("OCR_PDF_DPI", 200))

# ------------------------------------------------------------------ #
# Logging
# ------------------------------------------------------------------ #
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

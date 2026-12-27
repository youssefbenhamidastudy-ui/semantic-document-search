"""Semantic Document Search Engine - Core package."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEMO_DIR = DATA_DIR / "demo"
USER_UPLOADS_DIR = DATA_DIR / "user_uploads"
EVAL_DIR = DATA_DIR / "evaluation"
INDEX_DIR = DATA_DIR / "index"
REPORTS_DIR = PROJECT_ROOT / "reports"

DEFAULT_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".docx", ".md")

DEFAULT_CHUNK_SIZE = 160
DEFAULT_CHUNK_OVERLAP = 35

__version__ = "1.0.0"

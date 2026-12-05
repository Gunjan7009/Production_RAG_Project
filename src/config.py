
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

# OpenRouter configuration
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv(
    "OPENROUTER_BASE_URL",
    "https://openrouter.ai/api/v1"
)
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL")

# Embedding configuration
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

# ChromaDB configuration
CHROMA_DB_PATH = BASE_DIR / os.getenv(
    "CHROMA_DB_PATH", "./data/chroma_db"
)

CHROMA_COLLECTION_NAME = os.getenv(
    "CHROMA_COLLECTION_NAME",
    "company_documents"
)

# Document paths
DOCUMENTS_PATH = BASE_DIR / os.getenv(
    "DOCUMENTS_PATH", "./data/raw"
)

PROCESSED_PATH = BASE_DIR / os.getenv(
    "PROCESSED_PATH", "./data/processed"
)

# Retrieval configuration
TOP_K = int(os.getenv("TOP_K", "5"))

# Application configuration
APP_ENV = os.getenv("APP_ENV", "development")


import os

from tools.paths import WORKSPACE


SUPPORTED_EXTENSIONS = [".txt", ".json", ".md", ".pdf"]

CHUNK_SIZE = 250
CHUNK_OVERLAP = 50

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_BATCH_SIZE = 32

RETRIEVAL_CANDIDATES = 15


RAG_STORAGE_DIR = WORKSPACE / "output" / "rag"

FAISS_INDEX_PATH = RAG_STORAGE_DIR / "vector_store.faiss"
METADATA_PATH = RAG_STORAGE_DIR / "vector_metadata.joblib"

API_KEY_ENV = "GEMINI_API_KEY"
BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

MAX_CONTEXT_CHUNKS = 3
# Approximate 1,000 tokens of English passage text, independent of corpus size.
PASSAGE_BYTE_BUDGET = 4000

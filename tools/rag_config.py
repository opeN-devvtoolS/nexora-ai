"""Small set of settings for document search."""

from tools.paths import WORKSPACE


SUPPORTED_EXTENSIONS = {".txt", ".md", ".json", ".pdf"}
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "gemini-3.1-flash-lite"
LLM_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
LLM_KEY_ENV = "GEMINI_API_KEY"

CHUNK_WORDS = 180
CHUNK_OVERLAP = 30
RETRIEVAL_CANDIDATES = 5
ANSWER_CHUNKS = 4

RAG_DIR = WORKSPACE / "output" / "rag"
INDEX_PATH = RAG_DIR / "index.faiss"
METADATA_PATH = RAG_DIR / "metadata.joblib"

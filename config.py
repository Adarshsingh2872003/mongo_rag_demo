"""Central configuration, loaded from environment variables / .env file."""
import os

from dotenv import load_dotenv

load_dotenv()

# --- MongoDB ---
MONGODB_URI = os.getenv("MONGODB_URI", "")
DB_NAME = os.getenv("DB_NAME", "rag_demo")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "documents")
CHAT_COLLECTION_NAME = os.getenv("CHAT_COLLECTION_NAME", "chat_history")
VECTOR_INDEX_NAME = os.getenv("VECTOR_INDEX_NAME", "vector_index")

# --- Assistant Profile ---
CANDIDATE_NAME = os.getenv("CANDIDATE_NAME", "Adarsh Singh")
AUTO_INGEST_DEFAULT = os.getenv("AUTO_INGEST_DEFAULT", "true").strip().lower() in {"1", "true", "yes"}

# --- Embeddings (local, free, runs on CPU) ---
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))  # must match the model above

# --- LLM (answer generation, via Groq) ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1000"))

# --- Chunking / retrieval ---
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "700"))      # characters per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))  # characters shared between chunks
TOP_K = int(os.getenv("TOP_K", "5"))                  # chunks retrieved per question

# --- Data ---
DEFAULT_DATA_FILE = os.path.join(os.path.dirname(__file__), "data", "Adarsh_Singh.pdf")


def validate() -> list[str]:
    """Return a list of human-readable config problems (empty list = all good)."""
    problems = []
    if not MONGODB_URI:
        problems.append("MONGODB_URI is not set in .env")
    if not GROQ_API_KEY:
        problems.append("GROQ_API_KEY is not set in .env")
    return problems

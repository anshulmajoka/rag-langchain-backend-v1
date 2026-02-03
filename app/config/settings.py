"""Configuration: paths, model names, retriever and chunk params, strategy names."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
# Project root (parent of src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"
CHROMA_DIR = DATA_DIR / "chroma_db"
CHUNKS_DB_PATH = DATA_DIR / "chunks.db"

# Ensure dirs exist (call init_paths() at startup if needed)
def init_paths() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# Chunking strategy names (used in SQLite, Chroma collection names, main_*.py)
CHUNKING_STRATEGIES = ("semantic", "recursive", "token", "fixed", "hybrid")

# Chunk params (tunable per strategy in chunking.py; here for reference)
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
# Token-based
CHUNK_TOKEN_SIZE = 256
# Fixed-size (characters)
FIXED_CHUNK_SIZE = 500

# Embedding model (sentence-transformers)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# Chroma collection name prefix
CHROMA_COLLECTION_PREFIX = "rag_"

# Retriever
RETRIEVER_K = int(os.getenv("RETRIEVER_K", "4"))
RETRIEVER_SCORE_THRESHOLD = float(os.getenv("RETRIEVER_SCORE_THRESHOLD", "0.0"))  # 0 = no filter

# LLM
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")  # ollama | openai
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
API_KEY = os.getenv("OPEN_ROUTER_API_KEY")
MONGO_URI = os.getenv("MOGO_URI")
# Eval
EVAL_DATA_DIR = PROJECT_ROOT / "eval" / "data"
mongo_collection_name = "chunks"

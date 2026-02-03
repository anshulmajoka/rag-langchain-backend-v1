"""All five chunking strategies with a single factory: get_chunker(strategy_name)."""

from typing import Any, List, Optional

from langchain_core.documents import Document
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
)

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHUNKING_STRATEGIES,
    CHUNK_TOKEN_SIZE,
    FIXED_CHUNK_SIZE,
)

# Optional: SemanticChunker requires langchain_experimental and an embeddings model
try:
    from langchain_experimental.text_splitter import SemanticChunker
    _HAS_SEMANTIC = True
except ImportError:
    _HAS_SEMANTIC = False


def _chunk_recursive(documents: List[Document]) -> List[Document]:
    """Recursive: split by [\\n\\n, \\n, space] until size. Preserves paragraphs/sentences."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(documents)


def _chunk_fixed(documents: List[Document]) -> List[Document]:
    """Fixed-size: simple character windows. May cut mid-sentence."""
    splitter = CharacterTextSplitter(
        chunk_size=FIXED_CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP // 2,
        separator="\n",
    )
    return splitter.split_documents(documents)


def _chunk_token(documents: List[Document]) -> List[Document]:
    """Token-based: chunk by token count (tiktoken). Aligns with LLM context windows."""
    try:
        enc = "cl100k_base"  # OpenAI-style
        splitter = TokenTextSplitter(
            chunk_size=CHUNK_TOKEN_SIZE,
            chunk_overlap=CHUNK_TOKEN_SIZE // 4,
            encoding_name=enc,
        )
    except Exception:
        splitter = TokenTextSplitter(
            chunk_size=CHUNK_TOKEN_SIZE,
            chunk_overlap=CHUNK_TOKEN_SIZE // 4,
            encoding_name="gpt2",
        )
    return splitter.split_documents(documents)


def _chunk_hybrid(documents: List[Document]) -> List[Document]:
    """
    Hybrid: Recursive first, then merge chunks smaller than min_size with the next chunk.
    Combines structure (recursive) with a minimum chunk size.
    """
    min_chunk_chars = 80
    chunks = _chunk_recursive(documents)
    merged: List[Document] = []
    buffer_content: str = ""
    buffer_meta: dict[str, Any] = {}
    for doc in chunks:
        content = doc.page_content.strip()
        meta = doc.metadata or {}
        if content and len(content) < min_chunk_chars and buffer_content:
            buffer_content += "\n\n" + content
            buffer_meta = buffer_meta or meta
        else:
            if buffer_content:
                merged.append(
                    Document(page_content=buffer_content.strip(), metadata=dict(buffer_meta))
                )
            buffer_content = content
            buffer_meta = meta
    if buffer_content:
        merged.append(Document(page_content=buffer_content.strip(), metadata=dict(buffer_meta)))
    return merged


def _chunk_semantic(
    documents: List[Document],
    embeddings: Any,
) -> List[Document]:
    """Semantic: split at semantic boundaries (sentence groups by similarity). Requires embeddings."""
    if not _HAS_SEMANTIC:
        raise ImportError(
            "SemanticChunker requires langchain-experimental. "
            "Install with: pip install langchain-experimental"
        )
    splitter = SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=95,
        min_chunk_size=CHUNK_SIZE // 2,
    )
    return splitter.split_documents(documents)


def get_chunker(
    strategy: str,
    embeddings: Optional[Any] = None,
) -> Any:
    """
    Return a callable that splits a list of Documents into chunks for the given strategy.
    For strategy='semantic', embeddings must be provided (e.g. HuggingFaceEmbeddings).
    """
    if strategy not in CHUNKING_STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}. Use one of {CHUNKING_STRATEGIES}")
    if strategy == "semantic":
        if embeddings is None:
            raise ValueError("Semantic chunking requires an embeddings model (e.g. HuggingFaceEmbeddings).")
        return lambda docs: _chunk_semantic(docs, embeddings)
    if strategy == "recursive":
        return _chunk_recursive
    if strategy == "token":
        return _chunk_token
    if strategy == "fixed":
        return _chunk_fixed
    if strategy == "hybrid":
        return _chunk_hybrid
    raise ValueError(f"Unknown strategy: {strategy}")


def chunk_documents(
    documents: List[Document],
    strategy: str,
    embeddings: Optional[Any] = None,
) -> List[Document]:
    """
    Split documents into chunks using the named strategy.
    For strategy='semantic', pass embeddings (e.g. from embeddings.get_embedding_model()).
    """
    chunker = get_chunker(strategy, embeddings=embeddings)
    if callable(chunker):
        return chunker(documents)
    return chunker

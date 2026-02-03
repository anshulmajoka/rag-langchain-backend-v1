"""Chroma create/persist per strategy; add_documents; get retriever."""

from pathlib import Path
from typing import Any, List

from langchain_core.documents import Document
# from langchain_community.vectorstores import Chroma
from langchain_chroma import Chroma

from src.config import (
    CHROMA_COLLECTION_PREFIX,
    CHROMA_DIR,
    CHUNKING_STRATEGIES,
    RETRIEVER_K,
    RETRIEVER_SCORE_THRESHOLD,
    init_paths,
)
from src.config.embeddings import get_embedding_model


def get_collection_name(strategy: str) -> str:
    """Chroma collection name for a chunking strategy."""
    if strategy not in CHUNKING_STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}. Use one of {CHUNKING_STRATEGIES}")
    return f"{CHROMA_COLLECTION_PREFIX}{strategy}"


def get_vector_store(
    strategy: str,
    persist_directory: Path | None = None,
    embedding_model: Any | None = None,
) -> Chroma:
    """Get or create a Chroma vector store for the given strategy."""
    init_paths()
    persist_dir = str(persist_directory or CHROMA_DIR)
    collection_name = get_collection_name(strategy)
    embeddings = embedding_model or get_embedding_model()
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )


def add_documents_to_store(
    strategy: str,
    documents: List[Document],
    embedding_model: Any | None = None,
) -> None:
    """Add chunk documents to the strategy's Chroma collection. Replaces existing content for that collection."""
    vs = get_vector_store(strategy=strategy, embedding_model=embedding_model)
    # Chroma doesn't have a clear "replace collection" API; we delete and re-add by using a fresh collection
    # Actually we use the same collection name - Chroma will add to it. To replace we need to delete collection first.
    # LangChain Chroma wrapper: we can create with the same name and add_documents; existing docs stay.
    # So we need to delete the collection first for idempotent re-ingest. Chroma PersistentClient get_or_create_collection.
    # Checking: Chroma.from_documents creates a new collection. If we call add_documents on an existing store it appends.
    # So for idempotent ingest we should delete the collection first. In langchain_community.vectorstores.Chroma we have
    # _client and we can do _client.delete_collection(name). Let me add a helper to clear the collection before add.
    client = vs._client
    try:
        client.delete_collection(name=get_collection_name(strategy))
    except Exception:
        pass
    vs = get_vector_store(strategy=strategy, embedding_model=embedding_model)
    vs.add_documents(documents)


def get_retriever(
    strategy: str,
    k: int | None = None,
    score_threshold: float | None = None,
    embedding_model: Any | None = None,
) -> Any:
    """Return a retriever for the strategy's Chroma collection."""
    k = k if k is not None else RETRIEVER_K
    score_threshold = score_threshold if score_threshold is not None else RETRIEVER_SCORE_THRESHOLD
    vs = get_vector_store(strategy=strategy, embedding_model=embedding_model)
    search_kwargs: dict[str, Any] = {"k": k}
    if score_threshold > 0:
        search_kwargs["score_threshold"] = score_threshold
    return vs.as_retriever(search_kwargs=search_kwargs)

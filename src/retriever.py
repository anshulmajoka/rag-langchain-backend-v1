"""Retriever config: k, score threshold, metadata filter. Delegates to store.get_retriever."""

from typing import Any

from src.v1.store import get_retriever as _get_retriever


def get_retriever(
    strategy: str,
    k: int | None = None,
    score_threshold: float | None = None,
    embedding_model: Any | None = None,
) -> Any:
    """Return a retriever for the given strategy (Chroma collection)."""
    return _get_retriever(
        strategy=strategy,
        k=k,
        score_threshold=score_threshold,
        embedding_model=embedding_model,
    )

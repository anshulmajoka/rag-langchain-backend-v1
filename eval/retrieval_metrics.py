"""Retrieval evaluation: recall@k, MRR, relevance."""

from typing import Any, List

from langchain_core.documents import Document


def recall_at_k(
    retrieved_docs: List[Document],
    relevant_text: str | None = None,
    relevant_chunk_ids: List[int] | None = None,
    k: int = 5,
) -> bool:
    """
    True if at least one of the top-k retrieved chunks is "relevant".
    Relevance: chunk content contains relevant_text, or chunk metadata chunk_id in relevant_chunk_ids.
    """
    if not relevant_text and not relevant_chunk_ids:
        return False
    top = retrieved_docs[:k]
    for doc in top:
        if relevant_text and relevant_text.strip().lower() in (doc.page_content or "").lower():
            return True
        if relevant_chunk_ids is not None and doc.metadata.get("chunk_id") in relevant_chunk_ids:
            return True
    return False


def compute_recall_at_k(
    retriever: Any,
    eval_examples: List[dict],
    k_values: List[int] = (1, 3, 5),
    relevance_key: str = "relevant_text",
) -> dict[str, float]:
    """
    For each example: run retriever(question), check if any top-k contains relevant_text.
    Returns {"recall@1": ..., "recall@3": ..., "recall@5": ...}.
    """
    n = len(eval_examples)
    if n == 0:
        return {f"recall@{k}": 0.0 for k in k_values}
    hits = {k: 0 for k in k_values}
    for ex in eval_examples:
        question = ex.get("question") or ex.get("query")
        if not question:
            continue
        relevant_text = ex.get(relevance_key) or ex.get("ground_truth")
        relevant_chunk_ids = ex.get("relevant_chunk_ids")
        docs = retriever.invoke(question)
        for k in k_values:
            if recall_at_k(docs, relevant_text=relevant_text, relevant_chunk_ids=relevant_chunk_ids, k=k):
                hits[k] += 1
    return {f"recall@{k}": hits[k] / n for k in k_values}


def mrr_at_k(
    retrieved_docs: List[Document],
    relevant_text: str | None = None,
    relevant_chunk_ids: List[int] | None = None,
    k: int = 5,
) -> float:
    """Mean Reciprocal Rank: 1/rank of first relevant doc, or 0 if none in top-k."""
    if not relevant_text and not relevant_chunk_ids:
        return 0.0
    for i, doc in enumerate(retrieved_docs[:k]):
        if relevant_text and relevant_text.strip().lower() in (doc.page_content or "").lower():
            return 1.0 / (i + 1)
        if relevant_chunk_ids is not None and doc.metadata.get("chunk_id") in relevant_chunk_ids:
            return 1.0 / (i + 1)
    return 0.0  # no relevant doc in top-k


def compute_mrr(
    retriever: Any,
    eval_examples: List[dict],
    k: int = 5,
    relevance_key: str = "relevant_text",
) -> float:
    """Average MRR over eval examples."""
    n = len(eval_examples)
    if n == 0:
        return 0.0
    total = 0.0
    for ex in eval_examples:
        question = ex.get("question") or ex.get("query")
        if not question:
            continue
        relevant_text = ex.get(relevance_key) or ex.get("ground_truth")
        relevant_chunk_ids = ex.get("relevant_chunk_ids")
        docs = retriever.invoke(question)
        total += mrr_at_k(docs, relevant_text=relevant_text, relevant_chunk_ids=relevant_chunk_ids, k=k)
    return total / n

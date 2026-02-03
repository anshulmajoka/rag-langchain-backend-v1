"""Single query entrypoint: accepts strategy and question."""

from src.v1.chain import invoke_rag


def run_query(question: str, strategy: str) -> str:
    """Run RAG for one question; returns answer string."""
    return invoke_rag(question, strategy=strategy)

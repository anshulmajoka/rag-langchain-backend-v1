"""Generation evaluation: faithfulness (groundedness), answer relevance (RAGAS or custom)."""

from typing import Any, List

# Optional RAGAS
try:
    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevance
    from datasets import Dataset
    _HAS_RAGAS = True
except ImportError:
    _HAS_RAGAS = False


def _format_contexts(contexts: List[str] | List[Any]) -> List[str]:
    if not contexts:
        return []
    return [c if isinstance(c, str) else getattr(c, "page_content", str(c)) for c in contexts]


def compute_faithfulness_and_relevance_ragas(
    questions: List[str],
    contexts_list: List[List[str]],
    answers: List[str],
    ground_truths: List[str],
) -> dict[str, float]:
    """
    Use RAGAS to compute faithfulness and answer_relevance.
    questions, contexts_list (list of context strings per question), answers, ground_truths must be same length.
    """
    if not _HAS_RAGAS:
        return {"faithfulness": 0.0, "answer_relevance": 0.0}
    n = len(questions)
    if n == 0:
        return {"faithfulness": 0.0, "answer_relevance": 0.0}
    # RAGAS expects contexts as list of strings per row (joined or as list)
    contexts_str = ["\n\n".join(_format_contexts(c)) for c in contexts_list]
    ds = Dataset.from_dict({
        "question": questions,
        "contexts": [[c] for c in contexts_str],
        "answer": answers,
        "ground_truth": ground_truths,
    })
    result = evaluate(ds, metrics=[faithfulness, answer_relevance])
    return {
        "faithfulness": float(result["faithfulness"]) if "faithfulness" in result else 0.0,
        "answer_relevance": float(result["answer_relevance"]) if "answer_relevance" in result else 0.0,
    }


def simple_faithfulness(answer: str, context: str) -> float:
    """
    Crude faithfulness: fraction of non-empty sentences in answer that appear (substring) in context.
    Fallback when RAGAS is not used.
    """
    if not answer or not context:
        return 0.0
    ctx_lower = context.lower()
    sentences = [s.strip() for s in answer.replace("!", ".").replace("?", ".").split(".") if s.strip()]
    if not sentences:
        return 1.0
    hits = sum(1 for s in sentences if s.lower() in ctx_lower or len(s) < 5)
    return hits / len(sentences)


def compute_simple_faithfulness(
    answers: List[str],
    contexts_list: List[List[str]],
) -> float:
    """Average simple faithfulness over examples."""
    n = len(answers)
    if n == 0:
        return 0.0
    total = 0.0
    for ans, ctxs in zip(answers, contexts_list):
        ctx = "\n\n".join(_format_contexts(ctxs))
        total += simple_faithfulness(ans, ctx)
    return total / n

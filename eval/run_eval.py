"""
Run eval per strategy; output comparison table.
Load dataset -> for each chunking strategy: run retrieval + RAG chain -> compute metrics -> print comparison.
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CHUNKING_STRATEGIES
from src.retriever import get_retriever
from src.v1.chain import build_rag_chain
from eval.dataset import get_eval_set
from eval.retrieval_metrics import compute_recall_at_k, compute_mrr
from eval.generation_metrics import (
    compute_faithfulness_and_relevance_ragas,
    compute_simple_faithfulness,
)


def run_retrieval_metrics(strategy: str, eval_examples: list, k_values: tuple = (1, 3, 5)) -> dict:
    """Run retrieval for each example and compute recall@k and MRR."""
    retriever = get_retriever(strategy=strategy)
    recall = compute_recall_at_k(retriever, eval_examples, k_values=list(k_values))
    mrr = compute_mrr(retriever, eval_examples, k=k_values[-1])
    return {"recall": recall, "mrr": mrr}


def run_generation_metrics(strategy: str, eval_examples: list) -> dict:
    """Run RAG chain for each example, collect contexts and answers, then compute faithfulness and relevance."""
    chain = build_rag_chain(strategy=strategy)
    questions = []
    contexts_list = []
    answers = []
    ground_truths = []
    retriever = get_retriever(strategy=strategy)
    for ex in eval_examples:
        q = ex.get("question") or ex.get("query")
        if not q:
            continue
        gt = ex.get("ground_truth", "")
        docs = retriever.invoke(q)
        ctxs = [d.page_content for d in docs]
        try:
            ans = chain.invoke(q)
        except Exception:
            ans = ""
        questions.append(q)
        contexts_list.append(ctxs)
        answers.append(ans)
        ground_truths.append(gt)
    if not questions:
        return {"faithfulness": 0.0, "answer_relevance": 0.0}
    try:
        out = compute_faithfulness_and_relevance_ragas(
            questions, contexts_list, answers, ground_truths
        )
    except Exception:
        out = {
            "faithfulness": compute_simple_faithfulness(answers, contexts_list),
            "answer_relevance": 0.0,
        }
    return out


def run_eval_for_strategy(strategy: str, eval_examples: list) -> dict:
    """Full eval for one strategy: retrieval + generation metrics."""
    retrieval = run_retrieval_metrics(strategy, eval_examples)
    generation = run_generation_metrics(strategy, eval_examples)
    return {
        "strategy": strategy,
        "recall@1": retrieval["recall"].get("recall@1", 0.0),
        "recall@3": retrieval["recall"].get("recall@3", 0.0),
        "recall@5": retrieval["recall"].get("recall@5", 0.0),
        "mrr": retrieval["mrr"],
        "faithfulness": generation.get("faithfulness", 0.0),
        "answer_relevance": generation.get("answer_relevance", 0.0),
    }


def _fmt(v: object) -> str:
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def print_comparison_table(results: list[dict]) -> None:
    """Print a comparison table of metrics per strategy."""
    if not results:
        print("No results to display.")
        return
    headers = ["strategy", "recall@1", "recall@3", "recall@5", "mrr", "faithfulness", "answer_relevance"]
    col_widths = [max(len(str(h)), 8) for h in headers]
    for r in results:
        for i, h in enumerate(headers):
            col_widths[i] = max(col_widths[i], len(_fmt(r.get(h, ""))))
    sep = "+" + "+".join("-" * (w + 2) for w in col_widths) + "+"
    def row(vals: dict) -> str:
        cells = [_fmt(vals.get(h, "")).ljust(col_widths[i]) for i, h in enumerate(headers)]
        return "| " + " | ".join(cells) + " |"
    print(sep)
    print(row({h: h for h in headers}))
    print(sep)
    for r in results:
        print(row(r))
    print(sep)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Run RAG eval for all chunking strategies")
    parser.add_argument("--labeled", type=Path, default=None, help="Path to labeled_qa.json")
    parser.add_argument("--synthetic", type=Path, default=None, help="Path to synthetic_qa.json")
    parser.add_argument("--output", type=Path, default=None, help="Write results JSON here")
    parser.add_argument("--strategies", nargs="*", default=list(CHUNKING_STRATEGIES), help="Strategies to eval")
    args = parser.parse_args()
    eval_examples = get_eval_set(labeled_path=args.labeled, synthetic_path=args.synthetic)
    if not eval_examples:
        print("No eval examples found. Add eval/data/labeled_qa.json or eval/data/synthetic_qa.json")
        print("Format: list of { \"question\", \"ground_truth\", optional \"relevant_text\" }")
        sys.exit(1)
    print(f"Running eval on {len(eval_examples)} examples for strategies: {args.strategies}\n")
    results = []
    for strategy in args.strategies:
        try:
            r = run_eval_for_strategy(strategy, eval_examples)
            results.append(r)
        except Exception as e:
            print(f"Strategy {strategy} failed: {e}")
            results.append({
                "strategy": strategy,
                "recall@1": 0.0, "recall@3": 0.0, "recall@5": 0.0,
                "mrr": 0.0, "faithfulness": 0.0, "answer_relevance": 0.0,
            })
    print_comparison_table(results)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()

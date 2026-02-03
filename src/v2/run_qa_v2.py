"""
Shared: run QA for a given strategy. Used by main_*.py.
Interactive loop or single query from argv.
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.v2.chain_v2 import vector_search
from src.config import CHUNKING_STRATEGIES


def run_qa_loop(strategy: str, verbose: bool = True) -> None:
    """Interactive QA loop: prompt for questions, print answers."""
    if strategy not in CHUNKING_STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}. Use one of {CHUNKING_STRATEGIES}")
    print(f"RAG QA (strategy={strategy}). Type a question or 'quit' to exit.\n")
    print("💡 Tip: Set RAG_VERBOSE=false to disable detailed logs\n")
    while True:
        try:
            q = input("Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("quit", "exit", "q"):
            break
        try:
            # answer = invoke_rag(q, strategy=strategy, verbose=verbose)
            answer = vector_search(q, strategy=strategy, verbose=verbose)
            if not verbose:
                print(f"\nAnswer: {answer}\n")
        except Exception as e:
            print(f"Error: {e}\n")


def run_qa_single(question: str, strategy: str) -> str:
    """Single question; returns answer."""
    search = vector_search(question, strategy=strategy)
    json.dump(search, sys.stdout, indent=2)
    return search


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Run RAG QA for a chunking strategy")
    parser.add_argument("strategy", choices=list(CHUNKING_STRATEGIES), help="Chunking strategy")
    parser.add_argument("question", nargs="?", default=None, help="Optional: single question (else interactive)")
    parser.add_argument("--verbose", action="store_true", default=True, help="Show detailed logs (chunks, context)")
    parser.add_argument("--quiet", action="store_true", help="Disable verbose logs")
    args = parser.parse_args()
    verbose = not args.quiet if args.quiet else args.verbose
    if args.question:
        print(run_qa_single(args.question, args.strategy))
    else:
        run_qa_loop(args.strategy, verbose=verbose)


if __name__ == "__main__":
    main()

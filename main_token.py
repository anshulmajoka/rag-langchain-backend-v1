"""Entry: ingest + QA using Token-based chunking."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.ingest import run_ingest
from scripts.run_qa import run_qa_loop, run_qa_single

STRATEGY = "token"


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="RAG with Token-based chunking")
    parser.add_argument("--ingest-only", action="store_true", help="Only run ingest, then exit")
    parser.add_argument("--qa-only", action="store_true", help="Skip ingest, only run QA")
    parser.add_argument("--docs", type=Path, default=None, help="Path to PDF file or directory for ingest")
    parser.add_argument("--quiet", action="store_true", help="Disable verbose logs (chunks, context)")
    parser.add_argument("question", nargs="?", default=None, help="Optional: single question (else interactive QA)")
    args = parser.parse_args()
    if not args.qa_only:
        run_ingest(STRATEGY, docs_path=args.docs)
    if args.ingest_only:
        return
    verbose = not args.quiet
    if args.question:
        print(run_qa_single(args.question, STRATEGY, verbose=verbose))
    else:
        run_qa_loop(STRATEGY, verbose=verbose)


if __name__ == "__main__":
    main()

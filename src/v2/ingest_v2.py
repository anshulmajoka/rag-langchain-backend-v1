"""
Shared ingest: load docs → chunk(strategy) → write to SQLite → read from SQLite by strategy → embed → Chroma.
"""

import sys
from pathlib import Path

# Add project root so we can import src
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CHUNKING_STRATEGIES
from src.loaders import load_docs
from src.chunking import chunk_documents
from src.v2.chunk_store_vector_v2 import read_chunks_by_strategy, backfill_embeddings
from src.config.embeddings import get_embedding_model


def run_ingest(
    strategy: str,
    docs_path: Path | None = None,
    force_reload: bool = True,
) -> int:
    """
    Load documents, chunk with the given strategy, store chunks in SQLite,
    then read chunks from SQLite, embed, and store in Chroma.
    Returns the number of chunks stored for this strategy.
    """
    if strategy not in CHUNKING_STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}. Use one of {CHUNKING_STRATEGIES}")
    # init_paths()
    # init_schema()
    # count = delete_chunks_by_strategy(strategy)
    # print(f"Deleted {count} chunks for strategy={strategy}.")
    documents = load_docs(docs_path)
    if not documents:
        print("No documents loaded. Place PDFs in data/docs/ or pass a path.")
        return 0

    # Chunk: for semantic we need embeddings
    embeddings = None
    if strategy == "semantic":
        embeddings = get_embedding_model()
    chunks = chunk_documents(documents, strategy, embeddings=embeddings)
    if not chunks:
        print("No chunks produced.")
        return 0

    #insert_chunks(strategy, chunks)
    chunks_from_db = read_chunks_by_strategy(strategy)
    if not chunks_from_db:
        print("No chunks read from SQLite.")
        return 0

    embedding_model = get_embedding_model() if strategy != "semantic" else embeddings
    backfill_embeddings(chunks_from_db, embedding_model)
    # add_documents_to_store(strategy, chunks_from_db, embedding_model=embedding_model)
    print(f"Ingest complete: strategy={strategy}, chunks={len(chunks_from_db)}")
    return len(chunks_from_db)



def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Ingest documents for a chunking strategy")
    parser.add_argument("strategy", choices=list(CHUNKING_STRATEGIES), help="Chunking strategy")
    parser.add_argument("--docs", type=Path, default=None, help="Path to PDF file or directory")
    args = parser.parse_args()
    run_ingest(args.strategy, docs_path=args.docs)


if __name__ == "__main__":
    main()

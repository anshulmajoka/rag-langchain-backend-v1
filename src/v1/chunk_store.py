"""SQLite chunk store: schema, insert chunks, read by strategy."""

import json
import sqlite3
from pathlib import Path
from typing import Any, List, Optional

from langchain_core.documents import Document

from src.config import CHUNKS_DB_PATH, CHUNKING_STRATEGIES, init_paths


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Return a connection to the chunks DB; ensure parent dir exists."""
    init_paths()
    path = db_path or CHUNKS_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def init_schema(conn: sqlite3.Connection | None = None) -> None:
    """Create chunks table if it does not exist."""
    conn = conn or get_connection()
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                strategy TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata_json TEXT,
                source TEXT,
                page INTEGER,
                doc_id TEXT,
                created_at TEXT DEFAULT (datetime('now'))
            )
        """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_strategy ON chunks(strategy)"
        )
        conn.commit()
    finally:
        if conn:
            conn.close()


def insert_chunks(
    strategy: str,
    documents: List[Document],
    conn: sqlite3.Connection | None = None,
) -> None:
    """Insert chunk documents for a given strategy. Replaces existing chunks for that strategy if any."""
    if strategy not in CHUNKING_STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}. Use one of {CHUNKING_STRATEGIES}")
    conn = conn or get_connection()
    try:
        # Delete existing chunks for this strategy so we can re-ingest idempotently
        conn.execute("DELETE FROM chunks WHERE strategy = ?", (strategy,))
        for doc in documents:
            meta = doc.metadata or {}
            metadata_json = json.dumps(meta)
            source = meta.get("source", "")
            page = meta.get("page")
            if page is not None and not isinstance(page, int):
                try:
                    page = int(page)
                except (TypeError, ValueError):
                    page = None
            conn.execute(
                """
                INSERT INTO chunks (strategy, content, metadata_json, source, page)
                VALUES (?, ?, ?, ?, ?)
                """,
                (strategy, doc.page_content, metadata_json, source, page),
            )
        conn.commit()
    finally:
        if conn:
            conn.close()


def read_chunks_by_strategy(
    strategy: str,
    conn: sqlite3.Connection | None = None,
) -> List[Document]:
    """Read all chunks for a strategy from SQLite and return as LangChain Documents."""
    if strategy not in CHUNKING_STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}. Use one of {CHUNKING_STRATEGIES}")
    conn = conn or get_connection()
    try:
        cur = conn.execute(
            "SELECT id, content, metadata_json, source, page FROM chunks WHERE strategy = ? ORDER BY id",
            (strategy,),
        )
        rows = cur.fetchall()
        docs: List[Document] = []
        for row in rows:
            meta: dict[str, Any] = {}
            if row["metadata_json"]:
                try:
                    meta = json.loads(row["metadata_json"])
                except json.JSONDecodeError:
                    pass
            if row["source"] is not None:
                meta["source"] = row["source"]
            if row["page"] is not None:
                meta["page"] = row["page"]
            meta["chunk_id"] = row["id"]
            docs.append(Document(page_content=row["content"], metadata=meta))
        return docs
    finally:
        if conn:
            conn.close()


def chunk_count_by_strategy(conn: sqlite3.Connection | None = None) -> dict[str, int]:
    """Return count of chunks per strategy (for inspection / comparison)."""
    conn = conn or get_connection()
    try:
        cur = conn.execute(
            "SELECT strategy, COUNT(*) AS cnt FROM chunks GROUP BY strategy"
        )
        return {row["strategy"]: row["cnt"] for row in cur.fetchall()}
    finally:
        if conn:
            conn.close()

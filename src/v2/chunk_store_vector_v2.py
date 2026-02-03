""" This Class purely based on vector db to insert and retrieve."""

import json
import sqlite3
from pathlib import Path
from typing import Any, List, Optional

from bson import ObjectId
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from pymongo import MongoClient

from app.config.settings import CHUNKS_DB_PATH, CHUNKING_STRATEGIES, MONGO_URI, init_paths


def get_connection(db_path: Path | None = None) -> MongoClient:
    """Return a connection to the chunks DB; ensure parent dir exists."""
    client = MongoClient(MONGO_URI)  # or Atlas URI
    # db = client["rag"]
    # collection = db["chunks"]
    return client


def init_schema(conn: sqlite3.Connection | None = None) -> None:
    """In MongoDB, collections are created automatically, so no schema initialization needed."""
    pass

def delete_chunks_by_strategy(strategy: str) -> int:
    """Delete all chunks for a given strategy from MongoDB. Returns the number of deleted documents."""
    client = get_connection()
    db = client["rag"]
    collection = db["chunks"]

    try:
        result = collection.delete_many({"strategy": strategy})
        return result.deleted_count
    finally:
        if not client:
            client.close()

def insert_chunks(
    strategy: str,
    documents: List[Document],
) -> None:
    """Insert chunk documents for a given strategy. Replaces existing chunks for that strategy if any."""
    if strategy not in CHUNKING_STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}. Use one of {CHUNKING_STRATEGIES}")

    client =  get_connection()
    db = client["rag"]
    collection = db["chunks"]

    try:
        # Delete existing chunks for this strategy so we can re-ingest idempotently
        collection.delete_many({"strategy": strategy})

        # Prepare documents for insertion
        docs_to_insert = []
        for doc in documents:
            meta = doc.metadata or {}
            source = meta.get("source", "")
            page = meta.get("page")
            if page is not None and not isinstance(page, int):
                try:
                    page = int(page)
                except (TypeError, ValueError):
                    page = None

            # Create document to insert
            doc_dict = {
                "strategy": strategy,
                "content": doc.page_content,
                "metadata": meta,
                "source": source,
                "page": page
            }
            docs_to_insert.append(doc_dict)

        # Insert all documents
        if docs_to_insert:
            collection.insert_many(docs_to_insert)

    finally:
        if client is not None:
            client.close()

def read_chunks_by_strategy(
        strategy: str,
        conn: MongoClient | None = None,
) -> List[Document]:
    """Read all chunks for a strategy from MongoDB and return as LangChain Documents."""
    if strategy not in CHUNKING_STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}. Use one of {CHUNKING_STRATEGIES}")

    client = conn or get_connection()
    db = client["rag"]
    collection = db["chunks"]

    try:
        # Find all chunks for the given strategy
        cursor = collection.find({"strategy": strategy}).sort("_id", 1)
        docs: List[Document] = []

        for item in cursor:
            meta = item.get("metadata", {})
            source = item.get("source")
            page = item.get("page")

            if source is not None:
                meta["source"] = source
            if page is not None:
                meta["page"] = page
            if "_id" in item:
                meta["chunk_id"] = str(item["_id"])  # Convert ObjectId to string

            docs.append(Document(page_content=item["content"], metadata=meta))

        return docs
    finally:
        if conn is None and client:
            client.close()


def chunk_count_by_strategy(conn: MongoClient | None = None) -> dict[str, int]:
    """Return count of chunks per strategy (for inspection / comparison)."""
    client = conn or get_connection()
    db = client["rag"]
    collection = db["chunks"]

    try:
        # Group by strategy and count
        pipeline = [
            {"$group": {"_id": "$strategy", "count": {"$sum": 1}}}
        ]
        result = list(collection.aggregate(pipeline))

        return {item["_id"]: item["count"] for item in result}
    finally:
        if conn is None and client:
            client.close()


def backfill_embeddings(chunks : List[Document],  embeddings : HuggingFaceEmbeddings):
    client = get_connection()
    db = client["rag"]
    collection = db["chunks"]

    texts = []

    for chunk in chunks:
         texts.append(chunk.page_content)


    vectors = embeddings.embed_documents(texts)

    try :
        for chunk, vector in zip(chunks, vectors):
            collection.update_one(
                {"_id": ObjectId(chunk.metadata["chunk_id"])},
                {"$set": {"embedding": vector}}
            )

    finally:
        client.close()
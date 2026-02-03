from typing import Any, Mapping

from pymongo import MongoClient
from pymongo.synchronous.collection import Collection
from app.config.settings import MONGO_URI


def get_db_connection() -> MongoClient:
    """Return a connection to the chunks DB; ensure parent dir exists."""
    client = MongoClient(MONGO_URI)  # or Atlas URI
    return client

def get_db_connection_by_collection(collection_name:str = "chunks") -> Collection[Mapping[str, Any] | Any]:
    """Return a connection to the chunks DB; ensure parent dir exists."""
    client = MongoClient(MONGO_URI)  # or Atlas URI
    db = client["rag"]
    collection = db[collection_name]
    return collection

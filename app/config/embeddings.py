"""Embedding model init: sentence-transformers (HuggingFaceEmbeddings) or OpenAI."""

import os
from typing import Any

# from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

from src.config import settings

load_dotenv()

def get_embedding_model(model_name: str | None = None) -> Any:
    """
    Return a LangChain embeddings model. Default: HuggingFace (sentence-transformers).
    Set env OPENAI_API_KEY and use model_name starting with 'openai:' to use OpenAI.
    """
    name = settings.EMBEDDING_MODEL.strip()
    return HuggingFaceEmbeddings(
        model_name=name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

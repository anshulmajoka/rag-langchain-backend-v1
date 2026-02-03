"""LCEL chain: retriever | format_docs | prompt | llm (strategy-aware)."""

import os
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from src.db.mongo_db import get_db_connection_by_collection
from src.prompts import RAG_PROMPT
from src.retriever import get_retriever

# Import logging utilities
try:
    from src.logging_utils import (
        print_retrieved_chunks,
        print_context_sent_to_llm,
        print_llm_response,
        print_rag_pipeline_summary,
    )
    _HAS_LOGGING = True
except ImportError:
    _HAS_LOGGING = False

# Enable/disable verbose logging via env var
VERBOSE_LOGS = os.getenv("RAG_VERBOSE", "true").lower() == "true"


def _format_docs(docs: list) -> str:
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


# def get_llm() -> Any:
#     """Return the configured LLM (Ollama or OpenAI)."""
#     from src.config import LLM_PROVIDER, OLLAMA_MODEL, OPENAI_MODEL
#     if LLM_PROVIDER == "openai":
#         from langchain_openai import ChatOpenAI
#         return ChatOpenAI(model=OPENAI_MODEL, temperature=0)
#     from langchain_community.chat_models import ChatOllama
#     return ChatOllama(model=OLLAMA_MODEL, temperature=0)

def get_llm() -> Any:
    """Return the configured LLM (Ollama or OpenAI)."""
    from langchain.chat_models import init_chat_model
    from src.config import API_KEY
    model = init_chat_model(
        model="gpt-4.1",
        model_provider="openai",
        base_url="https://openrouter.ai/api/v1",
        api_key= API_KEY,
        default_headers={
            "HTTP-Referer": "http://localhost.com",  # Optional. Site URL for rankings on openrouter.ai.
            "X-Title": "http://localhost.com",  # Optional. Site title for rankings on openrouter.ai.
        }
    )

    return model


def invoke_rag(question: str, strategy: str, verbose: bool | None = None, **retriever_kwargs: Any) -> str:
    """
    Run the RAG chain for a single question; returns the answer string.
    
    Args:
        question: The user's question
        strategy: Chunking strategy name
        verbose: If True, print detailed logs (chunks, context). If None, uses RAG_VERBOSE env var.
        **retriever_kwargs: Additional kwargs for retriever (k, score_threshold, etc.)
    """
    # Store retrieved docs and context for summary (avoid double retrieval)
    retrieved_docs = []
    formatted_context = ""
    
    if verbose is None:
        should_log = VERBOSE_LOGS and _HAS_LOGGING
    else:
        should_log = verbose and _HAS_LOGGING
    
    retriever = get_retriever(strategy=strategy, **retriever_kwargs)
    
    def _retrieve_and_log_with_store(question: str) -> str:
        nonlocal retrieved_docs, formatted_context
        docs = retriever.invoke(question)
        retrieved_docs = docs
        
        if should_log:
            print_retrieved_chunks(docs, question)
        
        formatted = _format_docs(docs)
        formatted_context = formatted
        
        if should_log:
            print_context_sent_to_llm(formatted, question)
        
        return formatted
    print(" Context sent to llm ")
    print(_retrieve_and_log_with_store(question))
    # llm = get_llm()
    # chain = (
    #     {"context": _retrieve_and_log_with_store, "question": RunnablePassthrough()}
    #     | RAG_PROMPT
    #     | llm
    #     | StrOutputParser()
    # )
    #
    # answer = chain.invoke(question)
    #
    answer =  " This is dummy response"
    if should_log:
        print_llm_response(answer)
        print_rag_pipeline_summary(
            question=question,
            num_chunks=len(retrieved_docs),
            context_length=len(formatted_context),
            answer=answer,
            strategy=strategy,
        )
    
    return answer


def build_rag_chain(strategy: str, verbose: bool | None = None, **retriever_kwargs: Any) -> Any:
    """
    Build the RAG LCEL chain for the given strategy (for advanced usage).
    retriever | format_docs | prompt | llm | StrOutputParser()
    
    Note: For most use cases, use invoke_rag() which includes logging.
    """
    retriever = get_retriever(strategy=strategy, **retriever_kwargs)
    llm = get_llm()
    
    def _retrieve_and_log(question: str) -> str:
        docs = retriever.invoke(question)
        if verbose is None:
            should_log = VERBOSE_LOGS and _HAS_LOGGING
        else:
            should_log = verbose and _HAS_LOGGING
        
        if should_log:
            print_retrieved_chunks(docs, question)
        
        formatted = _format_docs(docs)
        
        if should_log:
            print_context_sent_to_llm(formatted, question)
        
        return formatted
    
    chain = (
        {"context": _retrieve_and_log, "question": RunnablePassthrough()}
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )
    return chain

from src.config.embeddings import get_embedding_model

def vector_search(query: str, strategy: str, k: int = 3):
    """ No use of langchain just the plain vector search"""
    embedding = get_embedding_model()
    query_vector = embedding.embed_query(query)

    pipeline = [
        {
            "$vectorSearch": {
                "index": "vector_index",
                "path": "embedding",
                "queryVector": query_vector,
                "numCandidates": 100,
                "limit": k
            }
        },
        {
            "$project": {
                "_id": 0,
                "content": 1,
                "metadata": 1,
                "score": {"$meta": "vectorSearchScore"}
            }
        }
    ]

    aggregate = get_db_connection_by_collection().aggregate(pipeline)
    return list(aggregate)
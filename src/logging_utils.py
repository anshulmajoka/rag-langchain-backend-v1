"""Pretty logging utilities for RAG system: show retrieved chunks and context sent to LLM."""

import json
from typing import Any, List

from langchain_core.documents import Document


def print_separator(char: str = "=", width: int = 80) -> None:
    """Print a separator line."""
    print(char * width)


def print_header(text: str, char: str = "=", width: int = 80) -> None:
    """Print a centered header."""
    print_separator(char, width)
    padding = (width - len(text) - 2) // 2
    print(f"{char * padding} {text} {char * padding}")
    print_separator(char, width)


def print_chunk_info(chunk: Document, index: int, total: int) -> None:
    """Pretty print a single chunk with metadata."""
    print(f"\n📄 Chunk {index + 1}/{total}")
    print("-" * 80)
    if chunk.metadata:
        meta_str = json.dumps(chunk.metadata, indent=2, ensure_ascii=False)
        print(f"Metadata:\n{meta_str}")
    print(f"\nContent ({len(chunk.page_content)} chars):")
    print("-" * 80)
    # Print content with word wrap (simple version)
    content = chunk.page_content
    max_line_len = 76
    words = content.split()
    line = ""
    for word in words:
        if len(line) + len(word) + 1 <= max_line_len:
            line += (word + " ") if line else word
        else:
            if line:
                print(line)
            line = word
    if line:
        print(line)
    print("-" * 80)


def print_retrieved_chunks(docs: List[Document], question: str) -> None:
    """Pretty print all retrieved chunks for a question."""
    print_header(f"RETRIEVED CHUNKS (Question: {question[:60]}{'...' if len(question) > 60 else ''})")
    if not docs:
        print("⚠️  No chunks retrieved!")
        return
    print(f"\n✅ Retrieved {len(docs)} chunk(s)\n")
    for i, doc in enumerate(docs):
        print_chunk_info(doc, i, len(docs))
    print("\n")


def print_context_sent_to_llm(context: str, question: str, max_context_chars: int = 2000) -> None:
    """Pretty print the formatted context that will be sent to the LLM."""
    print_header("CONTEXT SENT TO LLM")
    print(f"\nQuestion: {question}\n")
    print(f"Context length: {len(context)} characters")
    if len(context) > max_context_chars:
        print(f"⚠️  Context truncated for display (showing first {max_context_chars} chars)")
        display_context = context[:max_context_chars] + "\n\n... [truncated] ..."
    else:
        display_context = context
    print("\n" + "=" * 80)
    print("FORMATTED CONTEXT:")
    print("=" * 80)
    print(display_context)
    print("=" * 80)
    print()


def print_llm_response(answer: str) -> None:
    """Pretty print the LLM response."""
    print_header("LLM RESPONSE")
    print(f"\n{answer}\n")
    print_separator()


def print_rag_pipeline_summary(
    question: str,
    num_chunks: int,
    context_length: int,
    answer: str,
    strategy: str,
) -> None:
    """Print a summary of the RAG pipeline execution."""
    print_header("RAG PIPELINE SUMMARY")
    print(f"Strategy: {strategy}")
    print(f"Question: {question}")
    print(f"Retrieved chunks: {num_chunks}")
    print(f"Context length: {context_length} characters")
    print(f"Answer length: {len(answer)} characters")
    print_separator()

"""Document loading: PDF and optional directory loader."""

from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders.pdf import PyPDFDirectoryLoader  # type: ignore[attr-defined]

from src.config import DOCS_DIR, init_paths


def load_pdf(path: Path) -> List[Document]:
    """Load a single PDF file into LangChain Documents (page_content, metadata)."""
    loader = PyPDFLoader(str(path))
    return loader.load()


def load_docs_from_directory(
    directory: Path | None = None,
    glob: str = "**/*.pdf",
) -> List[Document]:
    """Load all PDFs from a directory. Normalizes to Document with page_content and metadata."""
    init_paths()
    dir_path = directory or DOCS_DIR
    if not dir_path.exists():
        return []
    loader = PyPDFDirectoryLoader(str(dir_path), glob=glob, silent_errors=True)
    return loader.load()


def load_docs(path_or_dir: Path | str | None = None) -> List[Document]:
    """
    Load documents: if path is a file, load that PDF; if directory or None, load all PDFs from DOCS_DIR.
    """
    init_paths()
    if path_or_dir is None:
        return load_docs_from_directory()
    p = Path(path_or_dir)
    if p.is_file():
        return load_pdf(p)
    if p.is_dir():
        return load_docs_from_directory(p)
    return []

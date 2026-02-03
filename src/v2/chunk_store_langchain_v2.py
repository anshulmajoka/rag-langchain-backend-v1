from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import get_embedding_model, CHUNKING_STRATEGIES
from src.db import mongo_db

embedding_model = get_embedding_model()

vector_store = MongoDBAtlasVectorSearch(
    collection= mongo_db.get_db_connection_by_collection(),
    embedding=embedding_model,
    index_name="embedding_index",  # Atlas index name
    text_key="text",               # where text will be stored
    embedding_key="embedding"      # where vectors will be stored
)


def __insert_chunks_to_mongodb(text_data:str, strategy: str = "fixed", chunk_size: int = 200 , chunk_overlap: int = 20) -> None:
    if strategy not in CHUNKING_STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}. Use one of {CHUNKING_STRATEGIES}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    docs = splitter.create_documents(
        [text_data],
        metadatas=[{"source": "langchain_blog"}]
    )

    vector_store.add_documents(docs)


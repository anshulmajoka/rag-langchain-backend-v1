import uuid

from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter

from app.models.chunk_request import ChunkingParams
from app.config import get_embedding_model, CHUNKING_STRATEGIES
from app.db import mongo_db

embedding_model = get_embedding_model()

vector_store = MongoDBAtlasVectorSearch(
    collection= mongo_db.get_db_connection_by_collection(),
    embedding=embedding_model,
    index_name="embedding_index",  # Atlas index name
    text_key="text",               # where text will be stored
    embedding_key="embedding"      # where vectors will be stored
)


def insert_text_chunks_to_mongodb(text_data:str, strategy: str, splitter: CharacterTextSplitter = None,  chunk_size: int = 200 , chunk_overlap: int = 20) -> str:


    # splitter = RecursiveCharacterTextSplitter(
    #     chunk_size=chunk_size,
    #     chunk_overlap=chunk_overlap
    # )
    file_id = str(uuid.uuid4())
    docs = splitter.create_documents(
    [text_data],
        metadatas=[{"source": "web-app", "doc_id":file_id, "strategy" :strategy}]
    )

    vector_store.add_documents(docs)
    return file_id

from langchain_text_splitters import CharacterTextSplitter

def insert_text(request: ChunkingParams):

    if request.strategy not in CHUNKING_STRATEGIES:
        raise ValueError(f"Unknown strategy: {request.strategy}. Use one of {CHUNKING_STRATEGIES}")

    chunk_type = request.chunkType
    text_splitter = None
    if request.strategy == "fixed" or request.strategy == "sliding_window":
        if chunk_type == "characters":
            text_splitter = CharacterTextSplitter(
                separator="\n",
                chunk_size=request.chunkSize,
                chunk_overlap=request.overlap,
            )
        elif chunk_type == "tokens":
            text_splitter = CharacterTextSplitter.from_tiktoken_encoder(
                chunk_size=request.chunkSize,
                chunk_overlap=request.overlap,
            )

        return insert_text_chunks_to_mongodb(request.text, request.strategy, text_splitter)

    return None


from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.models.chunk_request import ChunkingParams
from app.service.chunking_service import insert_text
import uuid

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory storage (use database in production)
files_storage = {}

class ChunkRequest(BaseModel):
    fileId: str
    strategy: str
    chunkSize: int
    overlap: int
    contextWindow: int
    topK: int

class RetrievalRequest(BaseModel):
    fileId: str
    query: str
    strategy: str
    chunkSize: int
    overlap: int
    contextWindow: int
    topK: int

@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    file_id = str(uuid.uuid4())
    content = await file.read()
    files_storage[file_id] = content.decode('utf-8')

    return {
        "fileId": file_id,
        "filename": file.filename
    }

@app.post("/api/chunk-text")
async def upload_text(request: ChunkingParams):
    print(request)
    file_id = insert_text(request)

    return {
        "fileId": file_id,
        "filename": "text saved"
    }


@app.post("/api/chunk")
async def run_chunking(request: ChunkRequest):
    content = files_storage.get(request.fileId, "")

    # Simple chunking logic (replace with your implementation)
    chunks = []
    chunk_size = request.chunkSize
    overlap = request.overlap

    for i in range(0, len(content), chunk_size - overlap):
        chunk_text = content[i:i + chunk_size]
        chunks.append({
            "id": f"chunk-{i}",
            "text": chunk_text,
            "index": i // (chunk_size - overlap),
            "length": len(chunk_text),
            "tags": []
        })

    avg_length = sum(c["length"] for c in chunks) / len(chunks) if chunks else 0

    return {
        "chunks": chunks,
        "totalChunks": len(chunks),
        "avgChunkLength": avg_length,
        "strategy": request.strategy
    }

@app.post("/api/retrieve")
async def run_retrieval(request: RetrievalRequest):
    # Simple keyword-based retrieval (replace with semantic search)
    content = files_storage.get(request.fileId, "")

    # This is a placeholder - implement actual retrieval logic
    results = [
        {
            "chunkId": "chunk-0",
            "text": "Sample relevant text...",
            "score": 0.95,
            "rank": 1
        }
    ]

    return {
        "results": results,
        "query": request.query,
        "timestamp": "2025-02-02T10:30:00Z"
    }



@app.post("/api/data")
async def saveData(request: dict):
    insert_chunks_to_mongodb(request['text'], request['strategy'], request['chunkSize'], request['overlap'])


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
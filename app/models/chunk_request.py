from pydantic import BaseModel
from typing import Literal

class ChunkingParams(BaseModel):
    strategy: Literal['character', 'sentence', 'markdown', 'fixed']
    chunkSize: int
    chunkType: Literal['characters', 'tokens']
    text: str
    overlap: int = 0
    contextWindow: int
    topK: int
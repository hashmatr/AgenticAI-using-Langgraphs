from typing import List
from pydantic import BaseModel, Field

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    top_n: int = Field(3, ge=1, le=10)
    hybrid: bool = True

class Citation(BaseModel):
    source: str
    page: int
    version: str

class QueryResponse(BaseModel):
    answer: str
    abstained: bool
    citations: List[Citation]
    latency_ms: dict

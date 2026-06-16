# -*- coding: utf-8 -*-
"""API 请求与响应模型。"""

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=10, ge=1, le=50)
    use_vector: bool = True
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)


class SearchResultItem(BaseModel):
    doc_id: str
    chunk_id: str = ""
    chunk_index: int = 0
    path: str
    title: str
    customer: str
    system: str
    doc_type: str
    date: str
    score: float
    similarity_percent: float
    snippet: str
    content_preview: str
    match_reasons: list[str]


class SearchResponse(BaseModel):
    query: str
    total: int
    results: list[SearchResultItem]


class HealthResponse(BaseModel):
    status: str
    indexed: bool
    stats: dict


class SuggestionsResponse(BaseModel):
    suggestions: list[str]


class DocumentResponse(BaseModel):
    doc_id: str
    path: str
    content: str


class RagRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=10, ge=1, le=50)
    use_vector: bool = True


class RagResponse(BaseModel):
    query: str
    total: int
    results: list[SearchResultItem]
    prompt: str
    answer: str

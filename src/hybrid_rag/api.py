"""API HTTP de recherche (consommée par le client TypeScript / un serveur MCP).

uvicorn hybrid_rag.api:app --port 8000
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .config import settings
from .embeddings import build_embedder
from .pipeline import HybridSearchEngine, SearchConfig
from .rerank import TEIReranker

app = FastAPI(title="Hybrid RAG Search", version="0.1.0")
_engine: HybridSearchEngine | None = None


def engine() -> HybridSearchEngine:
    global _engine
    if _engine is None:
        _engine = HybridSearchEngine(build_embedder(), TEIReranker(settings.rerank_url))
    return _engine


class SearchRequest(BaseModel):
    query: str
    groups: list[str] = Field(default_factory=lambda: ["all"])
    config: dict = Field(default_factory=dict)


class SearchHit(BaseModel):
    chunk_id: int
    title: str
    source_type: str
    lang: str
    score: float
    rerank_score: float | None
    channels: dict[str, int]


class SearchResponse(BaseModel):
    profile: str
    hits: list[SearchHit]
    context: str
    context_tokens: int
    timings_ms: dict[str, float]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    res = engine().search(req.query, req.groups, SearchConfig.from_dict(req.config))
    return SearchResponse(
        profile=res.profile,
        hits=[SearchHit(chunk_id=c.chunk_id, title=c.title, source_type=c.source_type, lang=c.lang,
                        score=c.score, rerank_score=c.rerank_score, channels=c.channels) for c in res.ranked],
        context=res.context_text,
        context_tokens=res.context_tokens,
        timings_ms=res.timings_ms,
    )

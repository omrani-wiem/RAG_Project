"""API HTTP : recherche + lecture des résultats d'expériences (consommée par l'interface web).

uvicorn hybrid_rag.api:app --port 8000
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .config import settings
from .embeddings import build_embedder
from .eval.stats import common_query_ids, compare_many, load_run_metrics
from .pipeline import HybridSearchEngine, SearchConfig
from .rerank import TEIReranker

RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "results"))
_SAFE_NAME = re.compile(r"^[\w\-.]+\.json$")

app = FastAPI(title="Hybrid RAG Search", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
_engine: HybridSearchEngine | None = None


def engine() -> HybridSearchEngine:
    global _engine
    if _engine is None:
        _engine = HybridSearchEngine(build_embedder(), TEIReranker(settings.rerank_url))
    return _engine


# ------------------------------------------------------------------ recherche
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
    n_tokens: int
    in_context: bool
    snippet: str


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
    try:
        res = engine().search(req.query, req.groups, SearchConfig.from_dict(req.config))
    except Exception as exc:  # base ou services indisponibles : message lisible
        raise HTTPException(503, f"Recherche impossible : {exc}") from exc
    in_ctx = {c.chunk_id for c in res.context}
    return SearchResponse(
        profile=res.profile,
        hits=[
            SearchHit(chunk_id=c.chunk_id, title=c.title, source_type=c.source_type, lang=c.lang,
                      score=c.score, rerank_score=c.rerank_score, channels=c.channels,
                      n_tokens=c.n_tokens, in_context=c.chunk_id in in_ctx, snippet=c.content[:400])
            for c in res.ranked
        ],
        context=res.context_text,
        context_tokens=res.context_tokens,
        timings_ms=res.timings_ms,
    )


# ------------------------------------------------------- résultats d'expériences
def _kind(data) -> str:
    if isinstance(data, dict) and "per_query" in data:
        return "run"
    if isinstance(data, dict) and "front" in data:
        return "pareto"
    if isinstance(data, dict) and "models" in data:
        return "bakeoff"
    if isinstance(data, list) and data and "selectivity" in data[0]:
        return "hnsw"
    return "other"


def _result_path(name: str) -> Path:
    if not _SAFE_NAME.match(name):
        raise HTTPException(400, "Nom de fichier invalide")
    path = RESULTS_DIR / name
    if not path.is_file():
        raise HTTPException(404, f"{name} introuvable dans {RESULTS_DIR}/")
    return path


@app.get("/results")
def list_results() -> list[dict]:
    if not RESULTS_DIR.is_dir():
        return []
    out = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        out.append({"name": path.name, "kind": _kind(data),
                    "summary": data.get("summary") if isinstance(data, dict) else None})
    return out


@app.get("/results/{name}")
def get_result(name: str):
    return json.loads(_result_path(name).read_text(encoding="utf-8"))


class CompareRequest(BaseModel):
    baseline: str
    runs: list[str]
    resamples: int = Field(10_000, ge=100, le=50_000)


@app.post("/compare")
def compare(req: CompareRequest) -> list[dict]:
    paths = [_result_path(req.baseline), *(_result_path(r) for r in req.runs)]
    ids = common_query_ids(paths)
    if not ids:
        raise HTTPException(400, "Aucune requête commune entre ces runs")
    base = load_run_metrics(paths[0], ids)
    cands = {Path(p).stem: load_run_metrics(p, ids) for p in paths[1:]}
    return [{"config": name, "n_queries": len(ids), **r.__dict__}
            for name, r in compare_many(base, cands, n_resamples=req.resamples)]

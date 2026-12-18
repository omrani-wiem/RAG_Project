"""Pipeline complet : routage → 4 canaux (sous RLS) → RRF → rerank → MMR → budget."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import numpy as np

from . import db
from .budget import compile_context
from .embeddings import Embedder
from .mmr import mmr
from .rerank import Reranker, rerank
from .retrieval import channels as ch
from .retrieval.fusion import rrf
from .retrieval.router import DEFAULT_WEIGHTS, classify
from .retrieval.types import CHANNELS, Candidate
from .serialization import overhead_per_item, serialize
from .tokens import count_tokens


@dataclass
class SearchConfig:
    """Espace des hyperparamètres optimisés (Lots 2 et 3)."""

    channel_k: int = 50
    rrf_k: float = 60.0
    weights: dict[str, dict[str, float]] = field(default_factory=lambda: {k: dict(v) for k, v in DEFAULT_WEIGHTS.items()})
    source_boost: dict[str, float] = field(default_factory=lambda: {"code": 1.0, "doc": 1.0, "meeting": 1.0})
    adaptive_routing: bool = True
    ef_search: int = 40
    ef_search_auto: bool = False  # ef_search ∝ 1 / sélectivité RLS
    rerank_top_k: int = 30
    rerank_budget_ms: float = 800.0
    mmr_lambda: float = 0.7
    token_budget: int = 2000
    compiler: str = "greedy"  # greedy | density | dp
    serialization: str = "mixed"  # mixed | structured
    final_k: int = 10

    @classmethod
    def from_dict(cls, d: dict) -> SearchConfig:
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        cfg = cls(**known)
        if "weights" in d:  # fusion partielle avec les valeurs par défaut
            base = {k: dict(v) for k, v in DEFAULT_WEIGHTS.items()}
            for qtype, w in d["weights"].items():
                base.setdefault(qtype, {}).update(w)
            cfg.weights = base
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)


def dynamic_ef_search(selectivity: float, base: int = 40, k: int = 50, cap: int = 1000) -> int:
    """Sous un filtre RLS de sélectivité s, HNSW ne garde qu'environ s·ef_search
    voisins visibles : on vise ef_search ≈ k / s, borné."""
    s = min(max(selectivity, 1e-3), 1.0)
    return int(min(cap, max(base, k / s)))


@dataclass
class SearchResult:
    query: str
    profile: str
    ranked: list[Candidate]  # liste classée finale (utilisée pour les métriques)
    context: list[Candidate]  # sous-ensemble compilé sous budget
    context_text: str
    context_tokens: int
    timings_ms: dict[str, float]

    @property
    def ranked_ids(self) -> list[int]:
        return [c.chunk_id for c in self.ranked]


class HybridSearchEngine:
    def __init__(self, embedder: Embedder, reranker: Reranker | None = None):
        self.embedder, self.reranker = embedder, reranker
        self._selectivity_cache: dict[tuple, float] = {}

    def selectivity(self, groups: Sequence[str]) -> float:
        key = tuple(sorted(groups))
        if key not in self._selectivity_cache:
            with db.connection() as conn:
                total, visible = conn.execute(
                    "SELECT count(*), count(*) FILTER (WHERE acl_groups && %s) FROM chunks", (list(groups),)
                ).fetchone()
            self._selectivity_cache[key] = visible / total if total else 1.0
        return self._selectivity_cache[key]

    def search(self, query: str, groups: Sequence[str], cfg: SearchConfig | None = None) -> SearchResult:
        cfg = cfg or SearchConfig()
        t: dict[str, float] = {}
        t0 = time.perf_counter()

        profile = classify(query)
        weights = cfg.weights.get(profile.qtype if cfg.adaptive_routing else "doc", {})
        qvec = self.embedder.embed([query], is_query=True)[0]
        t["embed"] = _lap(t0)

        ef = dynamic_ef_search(self.selectivity(groups), cfg.ef_search, cfg.channel_k) if cfg.ef_search_auto else cfg.ef_search
        t1 = time.perf_counter()
        with db.acl_session(groups, ef_search=ef) as conn:
            hits = {}
            for name in CHANNELS:
                if weights.get(name, 1.0) <= 0:
                    continue
                if name == "lexical":
                    hits[name] = ch.lexical(conn, query, profile.lang, cfg.channel_k)
                elif name == "dense":
                    hits[name] = ch.dense(conn, qvec, cfg.channel_k)
                elif name == "structural":
                    hits[name] = ch.structural(conn, query, cfg.channel_k)
                else:
                    hits[name] = ch.graph(conn, query, cfg.channel_k)
            t["channels"] = _lap(t1)

            ids = list({h.chunk_id for hs in hits.values() for h in hs})
            meta = _fetch_meta(conn, ids)
        tf = time.perf_counter()
        fused = rrf(
            hits, weights, k=cfg.rrf_k,
            source_types={i: m["source_type"] for i, m in meta.items()},
            source_boost=cfg.source_boost,
        )
        for c in fused:
            for key, value in meta[c.chunk_id].items():
                setattr(c, key, value)
        t["fusion"] = _lap(tf)

        ranked, info = rerank(self.reranker, query, fused, cfg.rerank_top_k, cfg.rerank_budget_ms)
        t["rerank"] = info["ms"]

        t2 = time.perf_counter()
        diversified = mmr(ranked[: max(cfg.rerank_top_k, cfg.final_k)], cfg.mmr_lambda)
        overhead = overhead_per_item(cfg.serialization)
        context = compile_context(diversified, cfg.token_budget, cfg.compiler, overhead)
        text = serialize(context, cfg.serialization)
        t["mmr_budget"] = _lap(t2)
        t["total"] = _lap(t0)

        return SearchResult(
            query=query,
            profile=profile.key,
            ranked=diversified[: cfg.final_k],
            context=context,
            context_text=text,
            context_tokens=count_tokens(text),
            timings_ms=t,
        )


def _lap(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000


def _fetch_meta(conn, ids: list[int]) -> dict[int, dict]:
    if not ids:
        return {}
    rows = conn.execute(
        """SELECT c.id, c.content, c.n_tokens, c.source_type, c.lang, d.title, c.embedding
           FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.id = ANY(%s)""",
        (ids,),
    ).fetchall()
    return {
        r[0]: {"content": r[1], "n_tokens": r[2], "source_type": r[3], "lang": r[4], "title": r[5],
               "embedding": np.asarray(r[6].to_numpy(), dtype=np.float32) if r[6] is not None else None}
        for r in rows
    }

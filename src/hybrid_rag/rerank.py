"""Réordonnancement par Cross-Encoder local sous budget de latence (< 800 ms).

Si le budget est dépassé, on conserve l'ordre de la fusion RRF (dégradation
contrôlée plutôt qu'un dépassement de la latence P95).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Protocol

import httpx

from .retrieval.types import Candidate


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: Sequence[str], timeout_s: float) -> list[float]: ...


class TEIReranker:
    def __init__(self, url: str, max_chars: int = 2000):
        self.url, self.max_chars, self.name = url.rstrip("/"), max_chars, "tei-cross-encoder"
        self._client = httpx.Client()

    def score(self, query: str, passages: Sequence[str], timeout_s: float) -> list[float]:
        resp = self._client.post(
            f"{self.url}/rerank",
            json={"query": query, "texts": [p[: self.max_chars] for p in passages], "raw_scores": True},
            timeout=timeout_s,
        )
        resp.raise_for_status()
        scores = [0.0] * len(passages)
        for item in resp.json():
            scores[item["index"]] = float(item["score"])
        return scores


class LocalCrossEncoder:
    """Variante in-process (sentence-transformers) pour les benchmarks sans TEI."""

    def __init__(self, model: str = "BAAI/bge-reranker-v2-m3"):
        from sentence_transformers import CrossEncoder

        self.model, self.name = CrossEncoder(model, max_length=512), f"st:{model}"

    def score(self, query: str, passages: Sequence[str], timeout_s: float) -> list[float]:
        return [float(s) for s in self.model.predict([(query, p) for p in passages])]


def rerank(
    reranker: Reranker | None,
    query: str,
    candidates: list[Candidate],
    top_k: int = 30,
    budget_ms: float = 800.0,
) -> tuple[list[Candidate], dict]:
    """Rerank les `top_k` premiers candidats ; renvoie (candidats, métadonnées)."""
    if reranker is None or not candidates or top_k <= 0:
        return candidates, {"reranked": False, "ms": 0.0}
    head, tail = candidates[:top_k], candidates[top_k:]
    t0 = time.perf_counter()
    try:
        scores = reranker.score(query, [c.content for c in head], timeout_s=budget_ms / 1000)
    except (httpx.TimeoutException, httpx.HTTPError):
        return candidates, {"reranked": False, "ms": (time.perf_counter() - t0) * 1000, "timeout": True}
    elapsed = (time.perf_counter() - t0) * 1000
    if elapsed > budget_ms:
        return candidates, {"reranked": False, "ms": elapsed, "timeout": True}
    for cand, s in zip(head, scores):
        cand.rerank_score = s
    head.sort(key=lambda c: -(c.rerank_score or 0.0))
    return head + tail, {"reranked": True, "ms": elapsed}

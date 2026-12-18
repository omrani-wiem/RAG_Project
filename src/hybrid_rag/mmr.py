"""Maximal Marginal Relevance pour la déduplication sémantique.

MMR(d) = λ · rel(d) − (1 − λ) · max_{s ∈ S} sim(d, s)
λ = 1 : pure pertinence ; λ → 0 : diversité maximale.
"""

from __future__ import annotations

import numpy as np

from .retrieval.types import Candidate


def _relevance(cands: list[Candidate]) -> np.ndarray:
    raw = np.array(
        [c.rerank_score if c.rerank_score is not None else c.score for c in cands], dtype=np.float64
    )
    span = raw.max() - raw.min()
    return (raw - raw.min()) / span if span > 0 else np.ones_like(raw)


def mmr(cands: list[Candidate], lam: float = 0.7, k: int | None = None) -> list[Candidate]:
    if not cands or lam >= 1.0 or any(c.embedding is None for c in cands):
        return cands[:k] if k else cands
    k = min(k or len(cands), len(cands))
    rel = _relevance(cands)
    emb = np.stack([c.embedding for c in cands]).astype(np.float64)
    emb /= np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
    sim = emb @ emb.T

    selected: list[int] = []
    max_sim = np.full(len(cands), -np.inf)
    remaining = np.ones(len(cands), dtype=bool)
    for _ in range(k):
        penalty = np.where(np.isfinite(max_sim), max_sim, 0.0)
        scores = np.where(remaining, lam * rel - (1 - lam) * penalty, -np.inf)
        best = int(np.argmax(scores))
        selected.append(best)
        remaining[best] = False
        max_sim = np.maximum(max_sim, sim[best])
    return [cands[i] for i in selected]

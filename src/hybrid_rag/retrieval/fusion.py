"""Reciprocal Rank Fusion pondérée.

score(d) = Σ_c  w_c · 1 / (k + rang_c(d))

Les poids w_c dépendent du type de requête (routeur) ; un multiplicateur par
type de source empêche le code d'écraser les documents (Lot 2).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .types import Candidate, Hit


def rrf(
    channel_hits: Mapping[str, Sequence[Hit]],
    weights: Mapping[str, float] | None = None,
    k: float = 60.0,
    source_types: Mapping[int, str] | None = None,
    source_boost: Mapping[str, float] | None = None,
    limit: int | None = None,
) -> list[Candidate]:
    weights = weights or {}
    acc: dict[int, Candidate] = {}
    for channel, hits in channel_hits.items():
        w = weights.get(channel, 1.0)
        if w <= 0:
            continue
        for rank, hit in enumerate(hits, start=1):
            cand = acc.setdefault(hit.chunk_id, Candidate(hit.chunk_id, 0.0))
            cand.score += w / (k + rank)
            cand.channels[channel] = rank
    if source_types and source_boost:
        for cand in acc.values():
            cand.score *= source_boost.get(source_types.get(cand.chunk_id, ""), 1.0)
    ranked = sorted(acc.values(), key=lambda c: (-c.score, c.chunk_id))
    return ranked[:limit] if limit else ranked

"""Métriques de restitution : Recall@k, MRR, nDCG@k (pertinence graduée possible)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def recall_at_k(ranked: Sequence, relevant: Mapping | set, k: int = 10) -> float:
    rel = set(relevant)
    if not rel:
        return 0.0
    return len(rel & set(ranked[:k])) / len(rel)


def mrr(ranked: Sequence, relevant: Mapping | set, k: int | None = None) -> float:
    rel = set(relevant)
    for i, doc in enumerate(ranked[:k] if k else ranked, start=1):
        if doc in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence, relevant: Mapping | set, k: int = 10) -> float:
    gains = relevant if isinstance(relevant, Mapping) else {d: 1 for d in relevant}
    dcg = sum((2 ** gains.get(d, 0) - 1) / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1))
    ideal = sorted(gains.values(), reverse=True)[:k]
    idcg = sum((2**g - 1) / math.log2(i + 1) for i, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0


METRICS = {
    "recall@10": lambda r, q: recall_at_k(r, q, 10),
    "mrr": lambda r, q: mrr(r, q),
    "ndcg@10": lambda r, q: ndcg_at_k(r, q, 10),
}


def evaluate_query(ranked: Sequence, relevant: Mapping | set) -> dict[str, float]:
    return {name: fn(ranked, relevant) for name, fn in METRICS.items()}

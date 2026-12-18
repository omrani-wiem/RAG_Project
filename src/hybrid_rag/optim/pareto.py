"""Front de Pareto multi-objectif (Qualité ↑, Latence P95 ↓, Tokens ↓)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

# sens de chaque objectif : +1 à maximiser, -1 à minimiser
DEFAULT_OBJECTIVES: dict[str, int] = {"ndcg@10": +1, "latency_p95_ms": -1, "tokens_mean": -1}


def dominates(a: Mapping[str, float], b: Mapping[str, float], objectives: Mapping[str, int]) -> bool:
    at_least_as_good = all(a[k] * s >= b[k] * s for k, s in objectives.items())
    strictly_better = any(a[k] * s > b[k] * s for k, s in objectives.items())
    return at_least_as_good and strictly_better


def pareto_front(
    points: Sequence[Mapping[str, float]], objectives: Mapping[str, int] = DEFAULT_OBJECTIVES
) -> list[int]:
    """Indices des points non dominés."""
    return [
        i for i, p in enumerate(points)
        if not any(dominates(q, p, objectives) for j, q in enumerate(points) if j != i)
    ]


def knee_point(
    points: Sequence[Mapping[str, float]],
    front: Sequence[int],
    objectives: Mapping[str, int] = DEFAULT_OBJECTIVES,
) -> int:
    """Point du front le plus proche de l'idéal (objectifs normalisés min-max)."""
    keys = list(objectives)
    lo = {k: min(points[i][k] for i in front) for k in keys}
    hi = {k: max(points[i][k] for i in front) for k in keys}

    def dist(i: int) -> float:
        d = 0.0
        for k, s in objectives.items():
            span = (hi[k] - lo[k]) or 1.0
            norm = (points[i][k] - lo[k]) / span
            d += (1 - norm) ** 2 if s > 0 else norm**2
        return d

    return min(front, key=dist)

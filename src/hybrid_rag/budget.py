"""Compilation du contexte sous budget strict de tokens (sac à dos 0-1).

Valeur d'un candidat : pertinence décroissante avec le rang (1 / log2(rang + 1)),
ce qui rend la valeur cohérente avec le nDCG. Poids : n_tokens + overhead de
sérialisation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .retrieval.types import Candidate


def item_values(cands: Sequence[Candidate]) -> list[float]:
    return [1.0 / math.log2(rank + 1) for rank in range(1, len(cands) + 1)]


def greedy(cands: Sequence[Candidate], budget: int, overhead: int = 0) -> list[Candidate]:
    """Glouton par ordre de rang : on ajoute tant que ça tient (O(n))."""
    out, used = [], 0
    for c in cands:
        w = c.n_tokens + overhead
        if used + w <= budget:
            out.append(c)
            used += w
    return out


def greedy_density(cands: Sequence[Candidate], budget: int, overhead: int = 0) -> list[Candidate]:
    """Glouton par densité valeur / tokens, puis réordonné par rang."""
    values = item_values(cands)
    order = sorted(range(len(cands)), key=lambda i: -values[i] / max(1, cands[i].n_tokens + overhead))
    chosen, used = [], 0
    for i in order:
        w = cands[i].n_tokens + overhead
        if used + w <= budget:
            chosen.append(i)
            used += w
    return [cands[i] for i in sorted(chosen)]


def exact_dp(
    cands: Sequence[Candidate], budget: int, overhead: int = 0, granularity: int = 1
) -> list[Candidate]:
    """Programmation dynamique exacte O(n · B / granularity).

    `granularity` > 1 arrondit les poids au supérieur : la solution reste
    admissible (jamais au-dessus du budget) et le calcul est plus rapide.
    """
    n = len(cands)
    if n == 0 or budget <= 0:
        return []
    g = max(1, granularity)
    cap = budget // g
    weights = [math.ceil((c.n_tokens + overhead) / g) for c in cands]
    values = item_values(cands)

    dp = np.zeros(cap + 1)
    keep = np.zeros((n, cap + 1), dtype=bool)
    for i in range(n):
        w = weights[i]
        if w > cap:
            continue
        candidate = dp[: cap + 1 - w] + values[i]
        better = candidate > dp[w:]
        keep[i, w:] = better
        dp[w:] = np.where(better, candidate, dp[w:])

    chosen, c = [], cap
    for i in range(n - 1, -1, -1):
        if keep[i, c]:
            chosen.append(i)
            c -= weights[i]
    return [cands[i] for i in sorted(chosen)]


COMPILERS = {"greedy": greedy, "density": greedy_density, "dp": exact_dp}


def compile_context(
    cands: Sequence[Candidate], budget: int, method: str = "greedy", overhead: int = 0
) -> list[Candidate]:
    return COMPILERS[method](cands, budget, overhead)

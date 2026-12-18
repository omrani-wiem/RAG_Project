import itertools

import numpy as np

from hybrid_rag.budget import exact_dp, greedy, greedy_density, item_values
from hybrid_rag.mmr import mmr
from hybrid_rag.retrieval.types import Candidate


def cands(tokens):
    return [Candidate(i, 1.0 / (i + 1), n_tokens=t) for i, t in enumerate(tokens)]


def value(sel, all_c):
    vals = item_values(all_c)
    idx = {c.chunk_id: i for i, c in enumerate(all_c)}
    return sum(vals[idx[c.chunk_id]] for c in sel)


def brute_force(all_c, budget):
    best = 0.0
    for r in range(len(all_c) + 1):
        for combo in itertools.combinations(all_c, r):
            if sum(c.n_tokens for c in combo) <= budget:
                best = max(best, value(combo, all_c))
    return best


def test_all_compilers_respect_budget():
    c = cands([500, 300, 900, 200, 400, 100])
    for fn in (greedy, greedy_density, exact_dp):
        assert sum(x.n_tokens for x in fn(c, 1000)) <= 1000


def test_dp_is_optimal_and_beats_greedy():
    rng = np.random.default_rng(0)
    for _ in range(20):
        c = cands(rng.integers(50, 600, size=8).tolist())
        budget = int(rng.integers(300, 1500))
        dp = exact_dp(c, budget)
        assert abs(value(dp, c) - brute_force(c, budget)) < 1e-9
        assert value(dp, c) >= value(greedy(c, budget), c) - 1e-9


def test_dp_granularity_stays_feasible():
    c = cands([123, 456, 789, 50, 333])
    sel = exact_dp(c, 800, overhead=10, granularity=16)
    assert sum(x.n_tokens + 10 for x in sel) <= 800


def test_mmr_removes_duplicates():
    base = np.array([1.0, 0.0, 0.0])
    c = [
        Candidate(0, 1.0, embedding=base),
        Candidate(1, 0.99, embedding=base + 1e-3),  # quasi-doublon
        Candidate(2, 0.5, embedding=np.array([0.0, 1.0, 0.0])),
    ]
    assert [x.chunk_id for x in mmr(c, lam=0.5, k=2)] == [0, 2]
    assert [x.chunk_id for x in mmr(c, lam=1.0, k=2)] == [0, 1]

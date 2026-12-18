import numpy as np
import pytest

from hybrid_rag.eval.metrics import mrr, ndcg_at_k, recall_at_k
from hybrid_rag.eval.splits import split_queries
from hybrid_rag.eval.stats import compare_many, holm_bonferroni, paired_bootstrap


def test_metrics():
    ranked = ["a", "b", "c", "d"]
    assert recall_at_k(ranked, {"b", "z"}, 10) == 0.5
    assert mrr(ranked, {"c"}) == pytest.approx(1 / 3)
    assert ndcg_at_k(ranked, {"a": 2, "b": 1}) == pytest.approx(1.0)
    assert ndcg_at_k(["b", "a"], {"a": 2, "b": 1}) < 1.0
    assert ndcg_at_k(ranked, {}) == 0.0


def test_split_is_deterministic_disjoint_and_complete():
    qs = [{"id": f"q{i}", "qtype": "doc" if i % 2 else "code", "lang": "fr"} for i in range(100)]
    s1, s2 = split_queries(qs), split_queries(list(reversed(qs)))
    ids = {k: {q["id"] for q in v} for k, v in s1.items()}
    assert ids == {k: {q["id"] for q in v} for k, v in s2.items()}
    assert not (ids["train"] & ids["test"]) and not (ids["val"] & ids["test"])
    assert sum(len(v) for v in ids.values()) == 100
    assert len(ids["train"]) == 60


def test_bootstrap_detects_real_improvement_only():
    rng = np.random.default_rng(1)
    a = rng.uniform(0.3, 0.7, 200)
    better = paired_bootstrap(a, a + 0.05 + rng.normal(0, 0.02, 200), n_resamples=2000)
    assert better.ci_low > 0 and better.p_value < 0.01
    same = paired_bootstrap(a, a + rng.normal(0, 0.05, 200), n_resamples=2000)
    assert same.ci_low < 0 < same.ci_high


def test_holm_bonferroni():
    adj, rej = holm_bonferroni([0.01, 0.04, 0.03, 0.20])
    assert adj == pytest.approx([0.04, 0.09, 0.09, 0.20])
    assert rej == [True, False, False, False]


def test_compare_many_applies_correction():
    rng = np.random.default_rng(2)
    base = {"ndcg@10": rng.uniform(0, 1, 50).tolist()}
    res = compare_many(base, {"same": {"ndcg@10": base["ndcg@10"]}}, n_resamples=500)
    assert res[0][1].significant is False

import time

import numpy as np

from hybrid_rag.embeddings import HashEmbedder, matryoshka
from hybrid_rag.ingest import chunk_code, detect_lang, extract_symbols
from hybrid_rag.optim.pareto import knee_point, pareto_front
from hybrid_rag.pipeline import SearchConfig, dynamic_ef_search
from hybrid_rag.policy.offline import OfflinePolicy, context_key
from hybrid_rag.retrieval.types import Candidate
from hybrid_rag.serialization import mixed, structured
from hybrid_rag.tokens import count_tokens


def test_pareto_front_and_knee():
    pts = [
        {"ndcg@10": 0.8, "latency_p95_ms": 900, "tokens_mean": 2000},
        {"ndcg@10": 0.7, "latency_p95_ms": 300, "tokens_mean": 1000},
        {"ndcg@10": 0.6, "latency_p95_ms": 400, "tokens_mean": 1500},  # dominé par le 2e
        {"ndcg@10": 0.75, "latency_p95_ms": 500, "tokens_mean": 1200},
    ]
    front = pareto_front(pts)
    assert front == [0, 1, 3]
    assert knee_point(pts, front) in front


def test_dynamic_ef_search_grows_with_selectivity():
    assert dynamic_ef_search(1.0) == 50
    assert dynamic_ef_search(0.10) == 500
    assert dynamic_ef_search(0.01) == 1000  # plafonné


def test_matryoshka_and_hash_embedder():
    v = matryoshka(np.ones((2, 3072)), 1536)
    assert v.shape == (2, 1536) and np.allclose(np.linalg.norm(v, axis=1), 1)
    assert matryoshka(np.ones((1, 1024)), 1536).shape == (1, 1536)
    e = HashEmbedder(256)
    a, b, c = e.embed(["row level security", "row-level security", "salaire annuel"])
    assert a @ b > a @ c


def test_ingest_helpers():
    src = "import os\n\nclass A:\n    def m(self):\n        pass\n\n\ndef f():\n    return 1\n"
    names = {(s.qualname, s.kind) for s in extract_symbols(src)}
    assert {("A", "class"), ("A.m", "method"), ("f", "function")} <= names
    assert len(chunk_code(src)) == 3
    assert detect_lang("comment configurer la sécurité pour les documents") == "fr"
    assert detect_lang("how to configure the index") == "en"


def test_serialization_formats():
    c = [Candidate(1, 0.5, content="hello world " * 20, title="T", source_type="doc", lang="en")]
    assert count_tokens(mixed(c)) < count_tokens(structured(c))


def test_search_config_partial_weights():
    cfg = SearchConfig.from_dict({"weights": {"code": {"dense": 0.1}}, "compiler": "dp"})
    assert cfg.weights["code"]["dense"] == 0.1 and cfg.weights["code"]["structural"] == 1.5
    assert cfg.compiler == "dp"


def test_offline_policy_learns_and_is_fast():
    arms = {"fast": {"rerank_top_k": 0}, "quality": {"rerank_top_k": 30}}
    code_q = "reciprocal_rank_fusion function"
    doc_q = "comment fonctionne la sécurité des lignes"
    logs = {
        "fast": [{"key": context_key(code_q), "ndcg@10": 0.8, "latency_ms": 100, "tokens": 1000}] * 5
        + [{"key": context_key(doc_q), "ndcg@10": 0.4, "latency_ms": 100, "tokens": 1000}] * 5,
        "quality": [{"key": context_key(code_q), "ndcg@10": 0.8, "latency_ms": 700, "tokens": 1000}] * 5
        + [{"key": context_key(doc_q), "ndcg@10": 0.9, "latency_ms": 700, "tokens": 1000}] * 5,
    }
    pol = OfflinePolicy.fit(arms, logs)
    assert pol.choose(code_q)[0] == "fast"
    assert pol.choose(doc_q)[0] == "quality"

    t0 = time.perf_counter()
    for _ in range(200):
        pol.choose(doc_q)
    assert (time.perf_counter() - t0) / 200 * 1000 < 5.0

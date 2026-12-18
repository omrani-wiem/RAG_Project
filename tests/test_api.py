import json

import pytest
from fastapi.testclient import TestClient

from hybrid_rag import api


def _run(path, ndcg):
    rows = [{"id": f"q{i}", "recall@10": v, "mrr": v, "ndcg@10": v, "latency_ms": 100, "tokens": 500}
            for i, v in enumerate(ndcg)]
    path.write_text(json.dumps({"config": {}, "summary": {"ndcg@10": sum(ndcg) / len(ndcg)},
                                "per_query": rows}), encoding="utf-8")


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "RESULTS_DIR", tmp_path)
    _run(tmp_path / "baseline_val.json", [0.5] * 30)
    _run(tmp_path / "better_val.json", [0.9] * 30)
    (tmp_path / "hnsw_sweep.json").write_text(json.dumps([{"selectivity": 0.01, "ef_search": 40}]))
    return TestClient(api.app)


def test_list_and_get_results(client):
    kinds = {r["name"]: r["kind"] for r in client.get("/results").json()}
    assert kinds == {"baseline_val.json": "run", "better_val.json": "run", "hnsw_sweep.json": "hnsw"}
    assert client.get("/results/hnsw_sweep.json").json()[0]["ef_search"] == 40


def test_rejects_path_traversal_and_missing(client):
    assert client.get("/results/..%2F..%2Fsecret.json").status_code in (400, 404)
    assert client.get("/results/absent.json").status_code == 404


def test_compare(client):
    res = client.post("/compare", json={"baseline": "baseline_val.json", "runs": ["better_val.json"],
                                        "resamples": 500}).json()
    ndcg = next(r for r in res if r["metric"] == "ndcg@10")
    assert ndcg["delta"] == pytest.approx(0.4) and ndcg["significant"] is True
    assert ndcg["n_queries"] == 30

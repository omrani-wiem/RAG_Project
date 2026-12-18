"""Exécution d'une configuration sur un jeu de requêtes annotées.

Les qrels référencent des `external_id` de documents (stables entre ingestions) ;
un document est pertinent si l'un de ses chunks est restitué. Format d'une requête :
{"id": "q1", "text": "...", "qtype": "code", "lang": "fr", "groups": ["eng"],
 "relevant": {"doc-id": 2, "autre-doc": 1}}
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import db
from ..pipeline import HybridSearchEngine, SearchConfig
from .metrics import evaluate_query


@dataclass
class RunResult:
    config: dict
    per_query: list[dict] = field(default_factory=list)

    def values(self, metric: str) -> list[float]:
        return [q[metric] for q in self.per_query]

    def summary(self) -> dict[str, float]:
        if not self.per_query:
            return {}
        out = {m: float(np.mean(self.values(m))) for m in ("recall@10", "mrr", "ndcg@10")}
        lat = self.values("latency_ms")
        out["latency_p50_ms"] = float(np.percentile(lat, 50))
        out["latency_p95_ms"] = float(np.percentile(lat, 95))
        out["tokens_mean"] = float(np.mean(self.values("tokens")))
        return out

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            json.dumps({"config": self.config, "summary": self.summary(), "per_query": self.per_query},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def chunk_to_doc_map() -> dict[int, str]:
    with db.connection() as conn:
        rows = conn.execute("SELECT c.id, d.external_id FROM chunks c JOIN documents d ON d.id = c.document_id")
        return dict(rows.fetchall())


def dedupe_docs(chunk_ids: Sequence[int], mapping: dict[int, str]) -> list[str]:
    seen, out = set(), []
    for cid in chunk_ids:
        doc = mapping.get(cid)
        if doc and doc not in seen:
            seen.add(doc)
            out.append(doc)
    return out


def run(
    engine: HybridSearchEngine,
    queries: Sequence[dict],
    cfg: SearchConfig,
    default_groups: Sequence[str] = ("all",),
    warmup: int = 2,
) -> RunResult:
    mapping = chunk_to_doc_map()
    for q in queries[:warmup]:  # chauffe des caches (HNSW, connexions)
        engine.search(q["text"], q.get("groups", default_groups), cfg)
    result = RunResult(cfg.to_dict())
    for q in queries:
        res = engine.search(q["text"], q.get("groups", default_groups), cfg)
        docs = dedupe_docs(res.ranked_ids, mapping)
        row = {"id": q["id"], "qtype": q.get("qtype"), "lang": q.get("lang"), "profile": res.profile,
               **evaluate_query(docs, q["relevant"]),
               "latency_ms": res.timings_ms["total"], "tokens": res.context_tokens}
        result.per_query.append(row)
    return result

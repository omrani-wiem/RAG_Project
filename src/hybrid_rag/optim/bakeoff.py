"""Bake-off des modèles d'embeddings (Lot 1), sans base de données.

Pour chaque modèle : on encode le corpus et les requêtes, on classe par cosinus
et on calcule les métriques par langue (fr / en / ar / code). On mesure aussi le
débit d'encodage et le coût en tokens des deux formats de sérialisation MCP.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from ..embeddings import Embedder
from ..eval.metrics import evaluate_query
from ..retrieval.types import Candidate
from ..serialization import FORMATS
from ..tokens import count_tokens


def bakeoff_embedder(embedder: Embedder, corpus: Sequence[dict], queries: Sequence[dict]) -> dict:
    t0 = time.perf_counter()
    doc_vecs = embedder.embed([f"{d['title']}\n{d['text']}" for d in corpus])
    encode_s = time.perf_counter() - t0
    q_vecs = embedder.embed([q["text"] for q in queries], is_query=True)
    ids = [d["id"] for d in corpus]

    per_slice: dict[str, list[dict]] = defaultdict(list)
    for q, v in zip(queries, q_vecs):
        order = np.argsort(-(doc_vecs @ v))
        m = evaluate_query([ids[i] for i in order[:10]], q["relevant"])
        per_slice["all"].append(m)
        per_slice[q.get("lang", "?")].append(m)
        if q.get("qtype") == "code":
            per_slice["code"].append(m)
    return {
        "model": embedder.name,
        "docs_per_s": len(corpus) / encode_s if encode_s else float("inf"),
        **{
            f"{sl}/{metric}": float(np.mean([m[metric] for m in rows]))
            for sl, rows in per_slice.items() for metric in rows[0]
        },
    }


def serialization_cost(corpus: Sequence[dict], k: int = 5) -> dict[str, float]:
    cands = [
        Candidate(i, 1.0 / (i + 1), content=d["text"][:800], title=d["title"],
                  source_type=d["source_type"], lang=d.get("lang", ""), channels={"dense": i + 1})
        for i, d in enumerate(corpus[:k])
    ]
    return {fmt: float(count_tokens(fn(cands))) for fmt, fn in FORMATS.items()}

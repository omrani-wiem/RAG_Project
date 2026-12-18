"""Réglage de hnsw.ef_search sous forte sélectivité RLS (1 %, 10 %, 50 %).

On crée des groupes synthétiques `sel_<p>` attribués à p % des chunks, puis on
mesure pour chaque ef_search le rappel du canal dense par rapport à un parcours
exact (index désactivé) et la latence. Résultat attendu : à 1 % de sélectivité,
un ef_search fixe trop bas renvoie moins de k voisins visibles.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np

from .. import db
from ..embeddings import Embedder
from ..retrieval import channels as ch

SELECTIVITIES = (0.01, 0.10, 0.50)


def assign_selectivity_groups(selectivities: Sequence[float] = SELECTIVITIES, seed: int = 7) -> None:
    """Ajoute le groupe `sel_<pct>` à une fraction aléatoire (déterministe) des chunks."""
    with db.connection() as conn:
        for s in selectivities:
            g = f"sel_{int(s * 100)}"
            conn.execute("UPDATE chunks SET acl_groups = array_remove(acl_groups, %s)", (g,))
            conn.execute(
                """UPDATE chunks SET acl_groups = array_append(acl_groups, %s)
                   WHERE abs(hashtextextended(id::text, %s)) %% 10000 < %s""",
                (g, seed, int(s * 10000)),
            )
        conn.commit()


def exact_neighbors(qvec: np.ndarray, group: str, k: int) -> list[int]:
    with db.acl_session([group], iterative_scan=False) as conn:
        conn.execute("SET LOCAL enable_indexscan = off")
        return [h.chunk_id for h in ch.dense(conn, qvec, k)]


def sweep(
    embedder: Embedder,
    queries: Sequence[str],
    ef_values: Sequence[int] = (20, 40, 80, 160, 320, 640),
    selectivities: Sequence[float] = SELECTIVITIES,
    k: int = 50,
    iterative_scan: bool = False,
) -> list[dict]:
    qvecs = embedder.embed(list(queries), is_query=True)
    rows = []
    for s in selectivities:
        group = f"sel_{int(s * 100)}"
        truth = [set(exact_neighbors(v, group, k)) for v in qvecs]
        for ef in ef_values:
            recalls, lats, counts = [], [], []
            for v, gt in zip(qvecs, truth):
                t0 = time.perf_counter()
                with db.acl_session([group], ef_search=ef, iterative_scan=iterative_scan) as conn:
                    got = [h.chunk_id for h in ch.dense(conn, v, k)]
                lats.append((time.perf_counter() - t0) * 1000)
                counts.append(len(got))
                recalls.append(len(gt & set(got)) / len(gt) if gt else 1.0)
            rows.append({
                "selectivity": s, "ef_search": ef, "iterative_scan": iterative_scan,
                "recall@k": float(np.mean(recalls)), "returned_mean": float(np.mean(counts)),
                "latency_p95_ms": float(np.percentile(lats, 95)),
            })
    return rows

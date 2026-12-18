"""Découpage train / validation / test strict et déterministe.

L'affectation dépend uniquement d'un hash de l'identifiant de la requête : une
requête ne change jamais de partition quand le jeu s'agrandit, et le test n'est
jamais vu pendant l'optimisation. La stratification se fait par (type, langue).
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterable


def _bucket(qid: str, salt: str) -> float:
    h = hashlib.sha256(f"{salt}:{qid}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def split_queries(
    queries: Iterable[dict],
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
    salt: str = "pfe-2027",
    stratify_by: tuple[str, ...] = ("qtype", "lang"),
) -> dict[str, list[dict]]:
    assert abs(sum(ratios) - 1.0) < 1e-9
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for q in queries:
        groups[tuple(q.get(k, "") for k in stratify_by)].append(q)

    out: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for items in groups.values():
        items = sorted(items, key=lambda q: _bucket(q["id"], salt))
        n = len(items)
        n_train = round(n * ratios[0])
        n_val = round(n * ratios[1])
        out["train"] += items[:n_train]
        out["val"] += items[n_train : n_train + n_val]
        out["test"] += items[n_train + n_val :]
    return out

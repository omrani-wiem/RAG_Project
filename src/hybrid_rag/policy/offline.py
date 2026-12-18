"""Politique d'inférence apprise hors-ligne (Lot 4).

Idée : pendant l'optimisation, on connaît pour chaque requête du train la
performance de K configurations candidates (bras). On apprend une table
« contexte → meilleur bras » ; à l'inférence, choisir la configuration revient à
extraire quelques features et faire une recherche dans un dictionnaire, ce qui
coûte quelques microsecondes (objectif < 5 ms).

Récompense d'un bras : qualité − α·latence_normalisée − β·tokens_normalisés.
Le contexte est (type de requête, langue, tranche de longueur, tranche de sélectivité).
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ..retrieval.router import classify


def length_bucket(query: str) -> str:
    n = len(query.split())
    return "short" if n <= 4 else "medium" if n <= 12 else "long"


def selectivity_bucket(s: float) -> str:
    return "rare" if s < 0.05 else "medium" if s < 0.3 else "broad"


def context_key(query: str, selectivity: float = 1.0) -> str:
    p = classify(query)
    return f"{p.qtype}|{p.lang}|{length_bucket(query)}|{selectivity_bucket(selectivity)}"


def backoff_keys(key: str) -> list[str]:
    """Du plus spécifique au plus général : on retire les features de droite à gauche."""
    parts = key.split("|")
    return ["|".join(parts[:i]) for i in range(len(parts), 0, -1)] + [""]


@dataclass
class OfflinePolicy:
    arms: dict[str, dict]  # nom du bras -> configuration (dict SearchConfig)
    table: dict[str, str] = field(default_factory=dict)  # contexte (ou préfixe) -> bras
    default_arm: str = ""

    @staticmethod
    def reward(row: Mapping[str, float], alpha: float, beta: float,
               lat_ref: float = 800.0, tok_ref: float = 2000.0) -> float:
        return row["ndcg@10"] - alpha * row["latency_ms"] / lat_ref - beta * row["tokens"] / tok_ref

    @classmethod
    def fit(
        cls,
        arms: dict[str, dict],
        logs: Mapping[str, Sequence[dict]],  # bras -> lignes par requête (RunResult.per_query + "key")
        alpha: float = 0.1,
        beta: float = 0.05,
        min_support: int = 3,
    ) -> OfflinePolicy:
        sums: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for arm, rows in logs.items():
            for row in rows:
                r = cls.reward(row, alpha, beta)
                for k in backoff_keys(row["key"]):
                    sums[k][arm] += r
                    counts[k][arm] += 1
        table = {}
        for k, per_arm in sums.items():
            eligible = {a: s / counts[k][a] for a, s in per_arm.items() if counts[k][a] >= min_support}
            if eligible:
                table[k] = max(eligible, key=eligible.get)
        default = table.get("", next(iter(arms)))
        return cls(arms=arms, table=table, default_arm=default)

    def choose(self, query: str, selectivity: float = 1.0) -> tuple[str, dict]:
        key = context_key(query, selectivity)
        for k in backoff_keys(key):
            if k in self.table:
                arm = self.table[k]
                return arm, self.arms[arm]
        return self.default_arm, self.arms[self.default_arm]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.__dict__, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> OfflinePolicy:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

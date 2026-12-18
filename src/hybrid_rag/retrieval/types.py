from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CHANNELS = ("structural", "lexical", "dense", "graph")


@dataclass(frozen=True)
class Hit:
    """Résultat brut d'un canal (rang implicite = position dans la liste)."""

    chunk_id: int
    score: float
    channel: str


@dataclass
class Candidate:
    """Candidat après fusion, enrichi au fil du pipeline."""

    chunk_id: int
    score: float
    content: str = ""
    n_tokens: int = 0
    source_type: str = ""
    lang: str = ""
    title: str = ""
    embedding: np.ndarray | None = None
    channels: dict[str, int] = field(default_factory=dict)  # canal -> rang (1-based)
    rerank_score: float | None = None

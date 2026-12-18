"""Routage adaptatif : classe la requête et choisit un profil de poids RRF."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..ingest import detect_lang

_CODE_HINTS = re.compile(
    r"(\w+\(\)|\w+\.\w+\(|[a-z]+_[a-z_]+|[a-z]+[A-Z]\w+|\bdef\b|\bclass\b|\bimport\b|"
    r"\bfunction\b|\bfonction\b|\bméthode\b|\bmethod\b|\.py\b|\.ts\b|\bstack ?trace\b|\berreur\b|\berror\b)"
)
_MEETING_HINTS = re.compile(
    r"\b(réunion|meeting|décid\w*|decid\w*|compte[- ]rendu|minutes|sprint|standup|اجتماع|قرار)\b",
    re.IGNORECASE,
)
_ENTITY_HINTS = re.compile(r"\b(qui|who|depend\w*|dépend\w*|relation|lié|linked|owner|responsable)\b", re.IGNORECASE)


@dataclass(frozen=True)
class QueryProfile:
    qtype: str  # code | meeting | relational | doc
    lang: str  # fr | en | ar

    @property
    def key(self) -> str:
        return f"{self.qtype}:{self.lang}"


DEFAULT_WEIGHTS: dict[str, dict[str, float]] = {
    "code": {"structural": 1.5, "lexical": 1.0, "dense": 0.8, "graph": 0.3},
    "meeting": {"structural": 0.0, "lexical": 1.0, "dense": 1.2, "graph": 0.8},
    "relational": {"structural": 0.2, "lexical": 0.8, "dense": 1.0, "graph": 1.5},
    "doc": {"structural": 0.2, "lexical": 1.0, "dense": 1.2, "graph": 0.5},
}


def classify(query: str) -> QueryProfile:
    lang = detect_lang(query)
    if _CODE_HINTS.search(query):
        qtype = "code"
    elif _MEETING_HINTS.search(query):
        qtype = "meeting"
    elif _ENTITY_HINTS.search(query):
        qtype = "relational"
    else:
        qtype = "doc"
    return QueryProfile(qtype, lang)

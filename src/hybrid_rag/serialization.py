"""Formats de sérialisation du contexte renvoyé via MCP (Lot 1).

- structured : JSON complet (métadonnées + contenu), facile à parser par l'agent ;
- mixed      : en-tête compact + contenu brut en Markdown, moins coûteux en tokens.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from .retrieval.types import Candidate
from .tokens import count_tokens


def structured(cands: Sequence[Candidate]) -> str:
    return json.dumps(
        {
            "results": [
                {
                    "id": c.chunk_id,
                    "title": c.title,
                    "source_type": c.source_type,
                    "lang": c.lang,
                    "score": round(c.rerank_score if c.rerank_score is not None else c.score, 4),
                    "channels": c.channels,
                    "content": c.content,
                }
                for c in cands
            ]
        },
        ensure_ascii=False,
    )


def mixed(cands: Sequence[Candidate]) -> str:
    blocks = []
    for i, c in enumerate(cands, 1):
        fence = "```" if c.source_type == "code" else ""
        body = f"{fence}\n{c.content}\n{fence}" if fence else c.content
        blocks.append(f"[{i}] {c.title} · {c.source_type}/{c.lang} · #{c.chunk_id}\n{body}")
    return "\n\n---\n\n".join(blocks)


FORMATS = {"structured": structured, "mixed": mixed}


def overhead_per_item(fmt: str) -> int:
    """Coût moyen (tokens) de l'enveloppe autour d'un chunk, utilisé par le sac à dos."""
    probe = Candidate(1, 0.5, content="", title="Titre du document", source_type="doc", lang="fr",
                      channels={"lexical": 1, "dense": 2})
    return count_tokens(FORMATS[fmt]([probe]))


def serialize(cands: Sequence[Candidate], fmt: str = "mixed") -> str:
    return FORMATS[fmt](cands)

"""Comptage de tokens (tiktoken si disponible, sinon approximation)."""

from __future__ import annotations

import re
from functools import lru_cache


@lru_cache(maxsize=1)
def _encoder():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # noqa: BLE001 - tiktoken absent ou hors-ligne
        return None


def count_tokens(text: str) -> int:
    enc = _encoder()
    if enc is not None:
        return len(enc.encode(text))
    # ~1 token par mot + ponctuation ; l'arabe et le code sont plus fragmentés
    return len(re.findall(r"\w+|[^\w\s]", text))

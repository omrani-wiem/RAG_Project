"""Fournisseurs d'embeddings interchangeables pour le bake-off (Lot 1).

Tous les vecteurs sont ramenés à `settings.embed_dim` (1536 par défaut) :
- troncature Matryoshka puis renormalisation L2 si le modèle produit plus de dimensions
  (Qwen3-Embedding-4B : 2560, 8B : 4096, OpenAI text-embedding-3-large : 3072) ;
- bourrage par zéros si le modèle en produit moins (BGE-M3 : 1024), ce qui préserve
  le cosinus et permet de garder une seule colonne VECTOR(1536).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Protocol

import httpx
import numpy as np

from .config import settings


def matryoshka(vectors: np.ndarray, dim: int) -> np.ndarray:
    """Tronque (ou complète) à `dim` dimensions puis renormalise en L2."""
    vectors = np.atleast_2d(np.asarray(vectors, dtype=np.float32))
    if vectors.shape[1] >= dim:
        out = vectors[:, :dim]
    else:
        out = np.zeros((vectors.shape[0], dim), dtype=np.float32)
        out[:, : vectors.shape[1]] = vectors
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.clip(norms, 1e-12, None)


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray: ...


class HashEmbedder:
    """Embedder déterministe sans modèle (feature hashing de n-grammes).

    Sert de référence basse dans le bake-off et permet de tester tout le pipeline hors-ligne.
    """

    name = "hash-ngram"

    def __init__(self, dim: int = 1536, n: int = 3):
        self.dim, self.n = dim, n

    def _features(self, text: str) -> list[str]:
        words = re.findall(r"\w+", text.lower())
        grams = [f"w:{w}" for w in words]
        for w in words:
            padded = f"#{w}#"
            grams += [f"c:{padded[i:i + self.n]}" for i in range(max(1, len(padded) - self.n + 1))]
        return grams

    def embed(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feat in self._features(text):
                h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
                out[row, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return matryoshka(out, self.dim)


class TEIEmbedder:
    """Text Embeddings Inference (Qwen3-Embedding, BGE-M3...)."""

    def __init__(self, url: str, model: str, dim: int, query_instruction: str = ""):
        self.url, self.dim, self.name = url.rstrip("/"), dim, f"tei:{model}"
        self.query_instruction = query_instruction
        self._client = httpx.Client(timeout=60)

    def embed(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        if is_query and self.query_instruction:
            texts = [f"{self.query_instruction}{t}" for t in texts]
        resp = self._client.post(f"{self.url}/embed", json={"inputs": list(texts), "normalize": True})
        resp.raise_for_status()
        return matryoshka(np.array(resp.json()), self.dim)


class OllamaEmbedder:
    def __init__(self, url: str, model: str, dim: int):
        self.url, self.model, self.dim, self.name = url.rstrip("/"), model, dim, f"ollama:{model}"
        self._client = httpx.Client(timeout=120)

    def embed(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        resp = self._client.post(f"{self.url}/api/embed", json={"model": self.model, "input": list(texts)})
        resp.raise_for_status()
        return matryoshka(np.array(resp.json()["embeddings"]), self.dim)


class OpenAIEmbedder:
    """API OpenAI : la troncature Matryoshka est faite côté serveur via `dimensions`."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-large", dim: int = 1536):
        self.model, self.dim, self.name = model, dim, f"openai:{model}"
        self._client = httpx.Client(
            timeout=60, headers={"Authorization": f"Bearer {api_key}"}, base_url="https://api.openai.com/v1"
        )

    def embed(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        resp = self._client.post(
            "/embeddings", json={"model": self.model, "input": list(texts), "dimensions": self.dim}
        )
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda d: d["index"])
        return matryoshka(np.array([d["embedding"] for d in data]), self.dim)


def build_embedder(provider: str | None = None, model: str | None = None) -> Embedder:
    provider = provider or settings.embed_provider
    model = model or settings.embed_model
    dim = settings.embed_dim
    if provider == "hash":
        return HashEmbedder(dim)
    if provider == "tei":
        instr = "Instruct: Given a search query, retrieve relevant passages\nQuery: " if "Qwen3" in model else ""
        return TEIEmbedder(settings.embed_url, model, dim, query_instruction=instr)
    if provider == "ollama":
        return OllamaEmbedder(settings.ollama_url, model, dim)
    if provider == "openai":
        return OpenAIEmbedder(settings.openai_api_key, model, dim)
    raise ValueError(f"Fournisseur d'embeddings inconnu : {provider}")

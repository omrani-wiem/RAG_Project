"""Configuration chargée depuis l'environnement (fichier .env optionnel)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()


@dataclass(frozen=True)
class Settings:
    database_url: str = field(
        default_factory=lambda: os.getenv("DATABASE_URL", "postgresql://rag:rag@localhost:5432/rag")
    )
    embed_provider: str = field(default_factory=lambda: os.getenv("EMBED_PROVIDER", "hash"))
    embed_model: str = field(default_factory=lambda: os.getenv("EMBED_MODEL", "BAAI/bge-m3"))
    embed_url: str = field(default_factory=lambda: os.getenv("EMBED_URL", "http://localhost:8082"))
    embed_dim: int = field(default_factory=lambda: int(os.getenv("EMBED_DIM", "1536")))
    rerank_url: str = field(default_factory=lambda: os.getenv("RERANK_URL", "http://localhost:8081"))
    rerank_budget_ms: float = field(
        default_factory=lambda: float(os.getenv("RERANK_BUDGET_MS", "800"))
    )
    ollama_url: str = field(default_factory=lambda: os.getenv("OLLAMA_URL", "http://localhost:11434"))
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))


settings = Settings()

"""Accès PostgreSQL : pool de connexions et session sous contrainte ACL."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from .config import settings

_pool: ConnectionPool | None = None


def get_pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        _pool = ConnectionPool(
            settings.database_url, min_size=1, max_size=8, configure=register_vector, open=True
        )
    return _pool


@contextmanager
def connection() -> Iterator[psycopg.Connection]:
    with get_pool().connection() as conn:
        yield conn


@contextmanager
def acl_session(
    groups: Sequence[str],
    ef_search: int | None = None,
    iterative_scan: bool = True,
) -> Iterator[psycopg.Connection]:
    """Transaction exécutée sous le rôle `rag_reader` avec les groupes de l'utilisateur.

    `SET LOCAL` garantit que le rôle, les groupes et `hnsw.ef_search` ne fuient pas
    vers une autre requête du pool.
    """
    with connection() as conn, conn.transaction():
        conn.execute("SET LOCAL ROLE rag_reader")
        conn.execute("SELECT set_config('app.user_groups', %s, true)", (",".join(groups),))
        if ef_search is not None:
            conn.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)}")
        if iterative_scan:
            # pgvector >= 0.8 : continue le parcours HNSW quand le filtre RLS élimine trop de voisins
            try:
                with conn.transaction():
                    conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            except psycopg.Error:
                pass
        yield conn

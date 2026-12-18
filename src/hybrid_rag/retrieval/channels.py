"""Les 4 canaux de recherche. Chaque fonction reçoit une connexion ouverte par
`db.acl_session` : la RLS filtre donc les lignes avant toute fusion."""

from __future__ import annotations

import re

import numpy as np

from .types import Hit

_TS_CONFIG = {"fr": "french", "en": "english", "ar": "arabic"}
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")


def lexical(conn, query: str, lang: str, k: int = 50) -> list[Hit]:
    """BM25 approché par ts_rank_cd (normalisation 32 : rang / (rang + 1))."""
    cfg = _TS_CONFIG.get(lang, "simple")
    rows = conn.execute(
        f"""SELECT id, ts_rank_cd(tsv, q, 32) AS s
            FROM chunks, websearch_to_tsquery('{cfg}', %s) q
            WHERE tsv @@ q
            ORDER BY s DESC LIMIT %s""",
        (query, k),
    ).fetchall()
    if not rows and cfg != "simple":  # repli multilingue
        return lexical(conn, query, "simple", k)
    return [Hit(r[0], float(r[1]), "lexical") for r in rows]


def dense(conn, query_vec: np.ndarray, k: int = 50, source_types: list[str] | None = None) -> list[Hit]:
    """Plus proches voisins cosinus via l'index HNSW (ef_search réglé dans la session)."""
    where = "WHERE source_type = ANY(%s)" if source_types else ""
    params: tuple = (query_vec,) + ((source_types,) if source_types else ()) + (query_vec, k)
    rows = conn.execute(
        f"""SELECT id, 1 - (embedding <=> %s) AS s FROM chunks {where}
            ORDER BY embedding <=> %s LIMIT %s""",
        params,
    ).fetchall()
    return [Hit(r[0], float(r[1]), "dense") for r in rows]


def structural(conn, query: str, k: int = 50) -> list[Hit]:
    """Correspondance floue (trigrammes) sur les symboles de code extraits par AST."""
    idents = [t for t in _IDENT.findall(query) if len(t) >= 3 and ("_" in t or "." in t or not t.islower())]
    idents = idents or [t for t in re.findall(r"\w{4,}", query)]
    if not idents:
        return []
    rows = conn.execute(
        """SELECT s.chunk_id, max(greatest(similarity(s.name, q), similarity(s.qualname, q))) AS sc
           FROM symbols s, unnest(%s::text[]) q
           WHERE s.name %% q OR s.qualname %% q
           GROUP BY s.chunk_id ORDER BY sc DESC LIMIT %s""",
        (idents, k),
    ).fetchall()
    return [Hit(r[0], float(r[1]), "structural") for r in rows]


def graph(conn, query: str, k: int = 50, max_depth: int = 2, as_of: str | None = None) -> list[Hit]:
    """Traversée récursive du graphe bitemporel depuis les entités citées dans la requête.

    Le score décroît avec la profondeur (1 / (1 + d)). `as_of` fixe le temps de validité ;
    seules les relations non remplacées (superseded_at = infinity) sont suivies.
    """
    rows = conn.execute(
        """WITH RECURSIVE seeds AS (
               SELECT id FROM entities
               WHERE %(q)s ILIKE '%%' || name || '%%' OR similarity(name, %(q)s) > 0.4
           ),
           walk(entity_id, depth) AS (
               SELECT id, 0 FROM seeds
               UNION
               SELECT CASE WHEN r.src_id = w.entity_id THEN r.dst_id ELSE r.src_id END, w.depth + 1
               FROM walk w
               JOIN relations r ON w.entity_id IN (r.src_id, r.dst_id)
               WHERE w.depth < %(depth)s
                 AND r.superseded_at = 'infinity'
                 AND coalesce(%(as_of)s::timestamptz, now()) <@ tstzrange(r.valid_from, r.valid_to)
           )
           SELECT m.chunk_id, max(1.0 / (1 + w.depth)) AS s
           FROM walk w JOIN entity_mentions m ON m.entity_id = w.entity_id
           GROUP BY m.chunk_id ORDER BY s DESC LIMIT %(k)s""",
        {"q": query, "depth": max_depth, "as_of": as_of, "k": k},
    ).fetchall()
    return [Hit(r[0], float(r[1]), "graph") for r in rows]

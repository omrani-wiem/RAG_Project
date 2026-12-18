"""Ingestion d'un corpus JSONL : découpage, symboles AST, entités, embeddings.

Format d'une ligne :
{"id": "...", "source_type": "code|doc|meeting", "lang": "fr|en|ar|code",
 "title": "...", "uri": "...", "acl_groups": ["eng"], "text": "...",
 "entities": [{"name": "...", "type": "..."}],
 "relations": [{"src": "...", "dst": "...", "rel": "...", "valid_from": "2025-01-01"}]}
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from .embeddings import Embedder
from .tokens import count_tokens

_ARABIC = re.compile(r"[\u0600-\u06FF]")


def detect_lang(text: str) -> str:
    """Heuristique légère FR / EN / AR (suffisante pour le routage)."""
    if len(_ARABIC.findall(text)) > 0.3 * max(1, len(re.findall(r"\w", text))):
        return "ar"
    words = set(re.findall(r"[a-zàâçéèêëîïôûùüÿœ]+", text.lower()))
    fr_markers = {"le", "la", "les", "des", "est", "une", "pour", "avec", "dans", "comment", "quel", "quelle"}
    en_markers = {"the", "is", "are", "and", "for", "with", "how", "what", "which", "of"}
    return "fr" if len(words & fr_markers) >= len(words & en_markers) and words & fr_markers else "en"


@dataclass
class Chunk:
    ord: int
    content: str
    n_tokens: int


@dataclass
class Symbol:
    name: str
    qualname: str
    kind: str
    lineno: int


def chunk_text(text: str, max_tokens: int = 256, overlap: int = 32) -> list[Chunk]:
    """Découpe par paragraphes, regroupés jusqu'à `max_tokens`, avec recouvrement."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[Chunk] = []
    buf: list[str] = []
    for para in paragraphs:
        candidate = "\n\n".join(buf + [para])
        if buf and count_tokens(candidate) > max_tokens:
            content = "\n\n".join(buf)
            chunks.append(Chunk(len(chunks), content, count_tokens(content)))
            tail = content.split()[-overlap:] if overlap else []
            buf = [" ".join(tail), para] if tail else [para]
        else:
            buf.append(para)
    if buf:
        content = "\n\n".join(buf)
        chunks.append(Chunk(len(chunks), content, count_tokens(content)))
    return chunks


def chunk_code(source: str, max_tokens: int = 384) -> list[Chunk]:
    """Découpe le code Python au niveau des définitions de premier niveau."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return chunk_text(source, max_tokens)
    lines = source.splitlines()
    bounds = [(n.lineno - 1 - len(getattr(n, "decorator_list", [])), n.end_lineno) for n in tree.body]
    pieces, cursor = [], 0
    for start, end in bounds:
        if start > cursor and "\n".join(lines[cursor:start]).strip():
            pieces.append("\n".join(lines[cursor:start]))
        pieces.append("\n".join(lines[start:end]))
        cursor = end
    if cursor < len(lines) and "\n".join(lines[cursor:]).strip():
        pieces.append("\n".join(lines[cursor:]))
    return [Chunk(i, p, count_tokens(p)) for i, p in enumerate(pieces) if p.strip()]


def extract_symbols(source: str) -> list[Symbol]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    out: list[Symbol] = []

    def visit(node: ast.AST, prefix: str = "", in_class: bool = False) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                q = f"{prefix}{child.name}"
                out.append(Symbol(child.name, q, "class", child.lineno))
                visit(child, q + ".", True)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                q = f"{prefix}{child.name}"
                out.append(Symbol(child.name, q, "method" if in_class else "function", child.lineno))
                visit(child, q + ".", False)
            elif isinstance(child, ast.Assign) and not prefix:
                for t in child.targets:
                    if isinstance(t, ast.Name):
                        out.append(Symbol(t.id, t.id, "variable", child.lineno))

    visit(tree)
    return out


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def ingest(records: Iterable[dict], embedder: Embedder, conn, batch_size: int = 32) -> int:
    """Insère les documents dans PostgreSQL (connexion propriétaire, hors RLS)."""
    n_chunks = 0
    for rec in records:
        lang = rec.get("lang") or ("code" if rec["source_type"] == "code" else detect_lang(rec["text"]))
        acl = rec.get("acl_groups") or ["all"]
        doc_id = conn.execute(
            """INSERT INTO documents (external_id, source_type, lang, title, uri, acl_groups)
               VALUES (%s, %s, %s, %s, %s, %s)
               ON CONFLICT (external_id) DO UPDATE SET title = EXCLUDED.title
               RETURNING id""",
            (rec["id"], rec["source_type"], lang, rec["title"], rec.get("uri"), acl),
        ).fetchone()[0]
        conn.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))

        is_code = rec["source_type"] == "code"
        chunks = chunk_code(rec["text"]) if is_code else chunk_text(rec["text"])
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            vectors = embedder.embed([f"{rec['title']}\n{c.content}" for c in batch])
            for chunk, vec in zip(batch, vectors):
                chunk_id = conn.execute(
                    """INSERT INTO chunks (document_id, ord, content, n_tokens, lang, source_type,
                                           acl_groups, embedding)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                    (doc_id, chunk.ord, chunk.content, chunk.n_tokens, lang, rec["source_type"], acl, vec),
                ).fetchone()[0]
                if is_code:
                    for sym in extract_symbols(chunk.content):
                        conn.execute(
                            "INSERT INTO symbols (chunk_id, name, qualname, kind, path) VALUES (%s,%s,%s,%s,%s)",
                            (chunk_id, sym.name, sym.qualname, sym.kind, rec.get("uri")),
                        )
                _link_entities(conn, chunk_id, chunk.content, rec.get("entities", []))
                n_chunks += 1
        _insert_relations(conn, rec.get("relations", []))
    conn.commit()
    return n_chunks


def _entity_id(conn, name: str, etype: str = "concept") -> int:
    return conn.execute(
        """INSERT INTO entities (name, type) VALUES (%s, %s)
           ON CONFLICT (name, type) DO UPDATE SET name = EXCLUDED.name RETURNING id""",
        (name, etype),
    ).fetchone()[0]


def _link_entities(conn, chunk_id: int, content: str, entities: list[dict]) -> None:
    low = content.lower()
    for ent in entities:
        if ent["name"].lower() in low:
            eid = _entity_id(conn, ent["name"], ent.get("type", "concept"))
            conn.execute(
                "INSERT INTO entity_mentions VALUES (%s, %s) ON CONFLICT DO NOTHING", (eid, chunk_id)
            )


def _insert_relations(conn, relations: list[dict]) -> None:
    for r in relations:
        conn.execute(
            """INSERT INTO relations (src_id, dst_id, rel, valid_from, valid_to)
               VALUES (%s, %s, %s, coalesce(%s::timestamptz, '-infinity'), coalesce(%s::timestamptz, 'infinity'))""",
            (_entity_id(conn, r["src"]), _entity_id(conn, r["dst"]), r["rel"], r.get("valid_from"), r.get("valid_to")),
        )

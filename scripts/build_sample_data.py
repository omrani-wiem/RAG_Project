"""Génère le mini-corpus de démonstration (data/sample/*.jsonl).

Corpus mixte : code Python, documentation FR/EN/AR, comptes-rendus de réunion,
avec ACL (groupes eng / product / hr / all), entités et relations bitemporelles.
"""

import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "sample"

CODE_RRF = '''"""Fusion des résultats de recherche."""


def reciprocal_rank_fusion(rankings, weights=None, k=60):
    """Combine several ranked lists with weighted RRF."""
    scores = {}
    for channel, ranking in rankings.items():
        w = (weights or {}).get(channel, 1.0)
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class FusionConfig:
    def __init__(self, k=60):
        self.k = k
'''

CODE_KNAPSACK = '''def knapsack_compile(chunks, budget):
    """0-1 knapsack over chunk token counts to fit the context window."""
    best = [0.0] * (budget + 1)
    for value, tokens in chunks:
        for cap in range(budget, tokens - 1, -1):
            best[cap] = max(best[cap], best[cap - tokens] + value)
    return best[budget]


def greedy_compile(chunks, budget):
    used, out = 0, []
    for value, tokens in chunks:
        if used + tokens <= budget:
            out.append((value, tokens))
            used += tokens
    return out
'''

CODE_ACL = '''import psycopg


def open_acl_session(conn, user_groups):
    """Run the transaction as rag_reader so Row-Level Security filters chunks."""
    conn.execute("SET LOCAL ROLE rag_reader")
    conn.execute("SELECT set_config('app.user_groups', %s, true)", (",".join(user_groups),))
    return conn


class PermissionDenied(Exception):
    pass
'''

CODE_RERANK = '''import httpx

RERANK_TIMEOUT_MS = 800


def cross_encoder_rerank(query, passages, url="http://tei:80"):
    """Call the TEI /rerank endpoint with a strict latency budget."""
    resp = httpx.post(f"{url}/rerank", json={"query": query, "texts": passages},
                      timeout=RERANK_TIMEOUT_MS / 1000)
    resp.raise_for_status()
    return sorted(resp.json(), key=lambda r: -r["score"])
'''

corpus = [
    {"id": "code-rrf", "source_type": "code", "lang": "code", "title": "search/fusion.py",
     "uri": "repo://search/fusion.py", "acl_groups": ["eng"], "text": CODE_RRF,
     "entities": [{"name": "RRF"}]},
    {"id": "code-knapsack", "source_type": "code", "lang": "code", "title": "context/compiler.py",
     "uri": "repo://context/compiler.py", "acl_groups": ["eng"], "text": CODE_KNAPSACK,
     "entities": [{"name": "knapsack"}]},
    {"id": "code-acl", "source_type": "code", "lang": "code", "title": "db/acl.py",
     "uri": "repo://db/acl.py", "acl_groups": ["eng"], "text": CODE_ACL,
     "entities": [{"name": "Row-Level Security"}]},
    {"id": "code-rerank", "source_type": "code", "lang": "code", "title": "search/rerank.py",
     "uri": "repo://search/rerank.py", "acl_groups": ["eng"], "text": CODE_RERANK,
     "entities": [{"name": "TEI"}, {"name": "Cross-Encoder"}]},

    {"id": "doc-rls-fr", "source_type": "doc", "lang": "fr", "title": "Sécurité : Row-Level Security",
     "acl_groups": ["eng", "product"],
     "text": "La sécurité au niveau des lignes (Row-Level Security) de PostgreSQL filtre les chunks "
             "visibles selon les groupes de l'utilisateur.\n\nChaque requête de recherche s'exécute sous "
             "le rôle rag_reader et la variable app.user_groups. Les permissions sont appliquées avant la "
             "fusion des canaux, ce qui évite toute fuite d'information dans le classement.",
     "entities": [{"name": "Row-Level Security"}, {"name": "PostgreSQL"}]},
    {"id": "doc-hnsw-en", "source_type": "doc", "lang": "en", "title": "Tuning HNSW in pgvector",
     "acl_groups": ["all"],
     "text": "pgvector builds an HNSW graph index for approximate nearest neighbour search. The parameter "
             "hnsw.ef_search controls the size of the candidate list at query time.\n\nWith a selective "
             "filter such as Row-Level Security, only a fraction of the candidates are visible, so "
             "ef_search must be increased, or iterative index scans enabled, to keep recall high.",
     "entities": [{"name": "HNSW"}, {"name": "pgvector"}, {"name": "Row-Level Security"}]},
    {"id": "doc-rrf-fr", "source_type": "doc", "lang": "fr", "title": "Fusion RRF des canaux",
     "acl_groups": ["all"],
     "text": "La Reciprocal Rank Fusion combine les classements des canaux structurel, lexical, dense et "
             "graphe. Chaque document reçoit la somme des poids divisés par k plus son rang.\n\nLes poids "
             "sont ajustés par type de requête pour éviter que le code n'écrase la documentation.",
     "entities": [{"name": "RRF"}]},
    {"id": "doc-bm25-en", "source_type": "doc", "lang": "en", "title": "Lexical search with tsvector",
     "acl_groups": ["all"],
     "text": "The lexical channel uses PostgreSQL full text search: a tsvector column indexed with GIN and "
             "ranked with ts_rank_cd, a BM25-like scoring function.\n\nLanguage specific configurations "
             "(french, english, arabic) apply stemming and stop words.",
     "entities": [{"name": "PostgreSQL"}, {"name": "BM25"}]},
    {"id": "doc-budget-fr", "source_type": "doc", "lang": "fr", "title": "Budget de tokens et sac à dos",
     "acl_groups": ["all"],
     "text": "Le contexte envoyé au modèle est limité par un budget strict de tokens. La sélection des "
             "passages est un problème du sac à dos 0-1.\n\nUne heuristique gloutonne est rapide, tandis "
             "que la programmation dynamique donne la solution exacte au prix d'une latence plus élevée.",
     "entities": [{"name": "knapsack"}]},
    {"id": "doc-mmr-en", "source_type": "doc", "lang": "en", "title": "Semantic deduplication with MMR",
     "acl_groups": ["all"],
     "text": "Maximal Marginal Relevance balances relevance and novelty. The lambda parameter trades off "
             "the reranker score against the similarity to passages already selected.\n\nA lower lambda "
             "removes near duplicate chunks from meetings and documentation.",
     "entities": [{"name": "MMR"}]},
    {"id": "doc-rls-ar", "source_type": "doc", "lang": "ar", "title": "أمان مستوى الصفوف",
     "acl_groups": ["all"],
     "text": "يقوم أمان مستوى الصفوف في قاعدة البيانات بتصفية المستندات حسب مجموعات المستخدم.\n\n"
             "يتم تطبيق الصلاحيات قبل دمج نتائج البحث للحفاظ على سرية المعلومات.",
     "entities": [{"name": "Row-Level Security"}]},
    {"id": "doc-embed-ar", "source_type": "doc", "lang": "ar", "title": "نماذج التضمين",
     "acl_groups": ["all"],
     "text": "تحول نماذج التضمين النصوص إلى متجهات كثيفة. يسمح اقتطاع ماتريوشكا بتقليص الأبعاد إلى 1536 "
             "مع الحفاظ على جودة البحث الدلالي.\n\nتمت مقارنة نماذج مفتوحة المصدر مثل BGE-M3 و Qwen3.",
     "entities": [{"name": "Matryoshka"}, {"name": "BGE-M3"}]},
    {"id": "doc-embed-en", "source_type": "doc", "lang": "en", "title": "Embedding model bake-off",
     "acl_groups": ["all"],
     "text": "We compare open source embedding models (Qwen3-Embedding 4B and 8B, BGE-M3) with hosted APIs. "
             "Matryoshka truncation reduces vectors to 1536 dimensions.\n\nEvaluation covers French, "
             "English, Arabic and code queries.",
     "entities": [{"name": "Matryoshka"}, {"name": "BGE-M3"}]},
    {"id": "doc-salary-hr", "source_type": "doc", "lang": "fr", "title": "Grille salariale 2026",
     "acl_groups": ["hr"],
     "text": "Document confidentiel : grille salariale et politique de rémunération 2026. Accès réservé "
             "aux ressources humaines.",
     "entities": []},

    {"id": "meet-sprint-fr", "source_type": "meeting", "lang": "fr", "title": "Réunion sprint 12",
     "acl_groups": ["eng", "product"],
     "text": "Compte-rendu de la réunion du sprint 12.\n\nDécision : le reranking Cross-Encoder passe par "
             "TEI avec un budget de 800 ms. Si le budget est dépassé on garde l'ordre RRF.\n\nAction : "
             "Sami mesure la latence P95 du reranker.",
     "entities": [{"name": "TEI"}, {"name": "Cross-Encoder"}, {"name": "Sami"}],
     "relations": [{"src": "Sami", "dst": "Cross-Encoder", "rel": "owns", "valid_from": "2026-01-01"}]},
    {"id": "meet-arch-en", "source_type": "meeting", "lang": "en", "title": "Architecture review",
     "acl_groups": ["eng"],
     "text": "Architecture review meeting.\n\nDecision: permissions are enforced with Row-Level Security "
             "before fusion. Lina owns the HNSW tuning under low selectivity.\n\nThe team decided to "
             "evaluate ef_search at 1, 10 and 50 percent selectivity.",
     "entities": [{"name": "Row-Level Security"}, {"name": "HNSW"}, {"name": "Lina"}],
     "relations": [{"src": "Lina", "dst": "HNSW", "rel": "owns", "valid_from": "2026-02-01"},
                   {"src": "HNSW", "dst": "pgvector", "rel": "part_of"}]},
    {"id": "meet-ar", "source_type": "meeting", "lang": "ar", "title": "اجتماع الفريق",
     "acl_groups": ["all"],
     "text": "محضر اجتماع الفريق.\n\nقرار: اعتماد ميزانية صارمة للرموز وضبط معامل لامدا في MMR.",
     "entities": [{"name": "MMR"}],
     "relations": [{"src": "MMR", "dst": "Cross-Encoder", "rel": "follows"}]},
]

queries = [
    # code
    ("q01", "code", "en", "reciprocal_rank_fusion function implementation", ["eng"], {"code-rrf": 2, "doc-rrf-fr": 1}),
    ("q02", "code", "fr", "où est définie la fonction knapsack_compile ?", ["eng"], {"code-knapsack": 2}),
    ("q03", "code", "en", "open_acl_session set_config app.user_groups", ["eng"], {"code-acl": 2, "doc-rls-fr": 1}),
    ("q04", "code", "en", "cross_encoder_rerank timeout", ["eng"], {"code-rerank": 2, "meet-sprint-fr": 1}),
    ("q05", "code", "fr", "classe FusionConfig paramètre k", ["eng"], {"code-rrf": 2}),
    ("q06", "code", "en", "greedy_compile token budget", ["eng"], {"code-knapsack": 2, "doc-budget-fr": 1}),
    # doc FR
    ("q07", "doc", "fr", "comment fonctionne la sécurité au niveau des lignes ?", ["eng"], {"doc-rls-fr": 2, "doc-rls-ar": 1}),
    ("q08", "doc", "fr", "sélection des passages sous budget de tokens", ["all"], {"doc-budget-fr": 2, "code-knapsack": 1}),
    ("q09", "doc", "fr", "pondération des canaux dans la fusion", ["all"], {"doc-rrf-fr": 2}),
    # doc EN
    ("q10", "doc", "en", "increase ef_search with selective filters", ["all"], {"doc-hnsw-en": 2}),
    ("q11", "doc", "en", "full text search stemming arabic french", ["all"], {"doc-bm25-en": 2}),
    ("q12", "doc", "en", "remove near duplicate passages", ["all"], {"doc-mmr-en": 2}),
    ("q13", "doc", "en", "compare open source embedding models", ["all"], {"doc-embed-en": 2, "doc-embed-ar": 1}),
    # doc AR
    ("q14", "doc", "ar", "كيف يتم تصفية المستندات حسب الصلاحيات", ["all"], {"doc-rls-ar": 2, "doc-rls-fr": 1}),
    ("q15", "doc", "ar", "اقتطاع ماتريوشكا للمتجهات", ["all"], {"doc-embed-ar": 2, "doc-embed-en": 1}),
    # meeting
    ("q16", "meeting", "fr", "quelle décision a été prise en réunion sur le reranking ?", ["eng"], {"meet-sprint-fr": 2}),
    ("q17", "meeting", "en", "what did the architecture meeting decide about permissions", ["eng"], {"meet-arch-en": 2}),
    ("q18", "meeting", "ar", "قرار الاجتماع حول ميزانية الرموز", ["all"], {"meet-ar": 2}),
    ("q19", "meeting", "fr", "compte-rendu sprint latence P95", ["eng"], {"meet-sprint-fr": 2}),
    # relational (graphe)
    ("q20", "relational", "en", "who owns HNSW tuning?", ["eng"], {"meet-arch-en": 2, "doc-hnsw-en": 1}),
    ("q21", "relational", "fr", "qui est responsable du Cross-Encoder ?", ["eng"], {"meet-sprint-fr": 2, "code-rerank": 1}),
    ("q22", "relational", "en", "what is pgvector linked to", ["all"], {"doc-hnsw-en": 2}),
    # ACL : seul le groupe hr voit ce document (voir tests d'intégration RLS)
    ("q23", "doc", "fr", "grille salariale rémunération", ["hr"], {"doc-salary-hr": 2}),
    ("q24", "doc", "fr", "budget de tokens programmation dynamique", ["all"], {"doc-budget-fr": 2}),
]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "corpus.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for doc in corpus:
            fh.write(json.dumps(doc, ensure_ascii=False) + "\n")
    with open(OUT / "queries.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for qid, qtype, lang, text, groups, rel in queries:
            fh.write(json.dumps({"id": qid, "text": text, "qtype": qtype, "lang": lang,
                                 "groups": groups, "relevant": rel}, ensure_ascii=False) + "\n")
    print(f"{len(corpus)} documents, {len(queries)} requêtes → {OUT}")


if __name__ == "__main__":
    main()

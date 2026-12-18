# Hybrid RAG Bench

Banc d'essai et d'optimisation multi-critères d'un moteur de recherche hybride (RAG)
sous contraintes d'ACL (PostgreSQL Row-Level Security) et de budget de tokens.

## Architecture

```
            requête (FR / EN / AR / code)
                        │
                 ┌──────▼──────┐
                 │   Routeur   │  type de requête → profil de poids
                 └──────┬──────┘
   ┌───────────┬────────┴───────┬────────────────┐
   ▼           ▼                ▼                ▼
Structurel   Lexical          Dense            Graphe
(symboles)  (BM25/tsvector)  (pgvector HNSW)  (CTE récursive, bitemporel)
   └───────────┴───────┬────────┴────────────────┘
          RLS appliquée AVANT la fusion (SET LOCAL app.user_groups)
                       ▼
            Reciprocal Rank Fusion pondérée
                       ▼
          Cross-Encoder local (TEI, budget < 800 ms)
                       ▼
               MMR (dédup sémantique, λ)
                       ▼
        Compilation sous budget de tokens (sac à dos 0-1 :
              glouton vs programmation dynamique)
                       ▼
          Sérialisation MCP (structured | mixed)
```

## Organisation

| Dossier | Contenu |
|---|---|
| `db/init/` | Schéma PostgreSQL 16 + pgvector (HNSW), tsvector, graphe bitemporel, RLS |
| `src/hybrid_rag/` | Moteur : embeddings, canaux, fusion, reranking, MMR, budget |
| `src/hybrid_rag/eval/` | Métriques (Recall@10, MRR, nDCG@10), split, bootstrap, Holm-Bonferroni |
| `src/hybrid_rag/optim/` | Grid search, Optuna multi-objectif, front de Pareto, ef_search |
| `src/hybrid_rag/policy/` | Politique d'inférence hors-ligne (< 5 ms) |
| `clients/ts/` | Client TypeScript de l'API de recherche |
| `web/` | Interface web React + TypeScript (recherche interactive, tableaux de bord d'expériences) |
| `experiments/configs/` | Configurations d'expériences (YAML) |
| `data/sample/` | Mini-corpus multilingue + requêtes annotées |

## Démarrage rapide

```bash
docker compose up -d postgres tei-reranker ollama
pip install -e ".[dev,ml]"
cp .env.example .env

python -m hybrid_rag.cli ingest data/sample/corpus.jsonl
python -m hybrid_rag.cli search "comment configurer le RLS ?" --groups eng,all
python -m hybrid_rag.cli evaluate experiments/configs/baseline.yaml
python -m hybrid_rag.cli optimize experiments/configs/optuna_rrf.yaml
pytest
```

## Interface web

```bash
# terminal 1 : API (lit aussi les résultats d'expériences dans results/)
uvicorn hybrid_rag.api:app --port 8000

# terminal 2 : interface
cd web && npm install && npm run dev      # http://localhost:5173
```

- **Recherche** : requête FR/EN/AR/code, groupes ACL, réglages du pipeline (reranking, λ MMR,
  budget de tokens, glouton vs DP, format MCP) ; affiche la latence par étape, le rang de chaque
  passage dans les 4 canaux, les passages retenus dans le contexte et le contexte compilé.
- **Expériences** : runs d'évaluation, comparaison statistique contre une référence (bootstrap
  apparié + Holm-Bonferroni, IC 95 %), front de Pareto des essais Optuna, rappel/latence HNSW selon
  `ef_search` et la sélectivité RLS, bake-off des embeddings. Chaque graphique a une vue tableau.

### Capture de l'interface

![Interface de recherche Hybrid RAG Bench affichant une requête, les latences du pipeline et les passages récupérés](docs/images/hybrid-rag-search.png)

![Interface de recherche Hybrid RAG Bench avec une requête en arabe et ses résultats](docs/images/hybrid-rag-search-ar.png)

## Lots de travail

1. **Bake-off** : modèles d'embeddings (Qwen3-Embedding, BGE-M3, API) avec troncature
   Matryoshka à 1536d, formats de sérialisation MCP.
2. **Hyperparamètres** : poids RRF par type de requête/source, routage adaptatif,
   `hnsw.ef_search` sous sélectivité RLS de 1 %, 10 %, 50 %.
3. **Reranking / MMR / budget** : Top-K du cross-encoder, λ du MMR, glouton vs DP,
   front de Pareto Qualité / Latence P95 / Tokens.
4. **Protocole** : split train/val/test strict, bootstrap apparié 10 000 tirages,
   IC 95 %, correction de Holm-Bonferroni, politique hors-ligne.

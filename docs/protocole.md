# Protocole expérimental

## 1. Données et partitions

- Requêtes annotées (`data/sample/queries.jsonl`) avec pertinence graduée (2 = très pertinent,
  1 = partiellement) sur des identifiants de documents stables.
- Découpage **60 / 20 / 20** stratifié par (type de requête, langue), déterministe
  (hash SHA-256 salé de l'identifiant) : `hybrid_rag.eval.splits.split_queries`.
- **train** : recherche d'hyperparamètres (grid / Optuna) ; **val** : choix sur le front de Pareto ;
  **test** : une seule évaluation finale, rapportée telle quelle.

## 2. Métriques

| Objectif | Mesure |
|---|---|
| Qualité | Recall@10, MRR, nDCG@10 (au niveau document, chunks dédupliqués) |
| Latence | P50 / P95 du pipeline complet (après 2 requêtes de chauffe) |
| Coût | tokens du contexte sérialisé envoyé au LLM |

## 3. Plan d'expériences

| Lot | Commande | Facteurs |
|---|---|---|
| 1 | `cli bakeoff experiments/configs/bakeoff.yaml` | modèle d'embedding × langue, format MCP |
| 2 | `cli optimize experiments/configs/optuna_rrf.yaml` | poids RRF par type, boost par source, rrf_k |
| 2 | `cli hnsw-sweep [--iterative]` | ef_search × sélectivité RLS (1 %, 10 %, 50 %) |
| 3 | `cli evaluate ...` sur `baseline`, `ablation_no_rerank`, `dp_budget` | Top-K rerank, λ MMR, glouton vs DP |
| 4 | `cli compare results/baseline_val.json results/*.json` | tests appariés |

## 4. Validation statistique

1. Pour chaque configuration candidate et chaque métrique : bootstrap apparié sur les requêtes,
   **10 000** rééchantillonnages, IC 95 % percentile de Δ = candidat − baseline.
2. p-valeur bilatérale par bootstrap centré sous H0.
3. Correction **Holm-Bonferroni** sur toute la famille (configurations × métriques), α = 0,05.
4. Une configuration n'est retenue que si elle est significativement meilleure en nDCG@10
   **et** ne dégrade pas la latence P95 au-delà du budget (800 ms pour le reranking).

## 5. Politique hors-ligne

Les journaux par requête de plusieurs configurations (« bras ») sur train servent à apprendre une
table contexte → bras (`policy/offline.py`), contexte = (type, langue, longueur, sélectivité RLS),
avec back-off vers les contextes plus généraux. Décision en quelques microsecondes (< 5 ms exigé),
validée sur val puis test contre la meilleure configuration statique.

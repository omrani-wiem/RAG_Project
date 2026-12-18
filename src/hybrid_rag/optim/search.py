"""Recherche d'hyperparamètres : grid search et optimisation bayésienne (Optuna).

L'optimisation se fait UNIQUEMENT sur la partition `train` (ou `val` pour la
sélection finale) ; la partition `test` est réservée au rapport.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from typing import Any

import optuna

from ..eval.runner import RunResult
from ..pipeline import SearchConfig
from ..retrieval.types import CHANNELS

Evaluate = Callable[[SearchConfig], RunResult]


def _set_path(d: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def grid_search(evaluate: Evaluate, base: dict, grid: dict[str, Sequence[Any]]) -> list[tuple[dict, RunResult]]:
    """Produit cartésien ; les clés pointées (`weights.code.dense`) ciblent les dictionnaires imbriqués."""
    results = []
    keys = list(grid)
    for combo in itertools.product(*(grid[k] for k in keys)):
        params = {k: v for k, v in zip(keys, combo)}
        cfg_dict = _deep_copy(base)
        for k, v in params.items():
            _set_path(cfg_dict, k, v)
        results.append((params, evaluate(SearchConfig.from_dict(cfg_dict))))
    return results


def suggest_config(trial: optuna.Trial, base: dict, qtypes: Sequence[str]) -> SearchConfig:
    cfg = _deep_copy(base)
    cfg["rrf_k"] = trial.suggest_int("rrf_k", 10, 120, step=10)
    cfg["weights"] = {
        qt: {c: trial.suggest_float(f"w.{qt}.{c}", 0.0, 2.0) for c in CHANNELS} for qt in qtypes
    }
    cfg["source_boost"] = {s: trial.suggest_float(f"boost.{s}", 0.5, 1.5) for s in ("code", "doc", "meeting")}
    cfg["rerank_top_k"] = trial.suggest_categorical("rerank_top_k", [0, 10, 20, 30, 50])
    cfg["mmr_lambda"] = trial.suggest_float("mmr_lambda", 0.3, 1.0)
    cfg["token_budget"] = trial.suggest_categorical("token_budget", [1000, 2000, 4000])
    cfg["compiler"] = trial.suggest_categorical("compiler", ["greedy", "density", "dp"])
    return SearchConfig.from_dict(cfg)


def bayesian_search(
    evaluate: Evaluate,
    base: dict,
    n_trials: int = 100,
    qtypes: Sequence[str] = ("code", "doc", "meeting", "relational"),
    seed: int = 42,
    storage: str | None = None,
    study_name: str = "rrf-hnsw-rerank",
) -> optuna.Study:
    """Optimisation multi-objectif (NSGA-II) : nDCG@10 ↑, latence P95 ↓, tokens ↓."""
    study = optuna.create_study(
        directions=["maximize", "minimize", "minimize"],
        sampler=optuna.samplers.NSGAIISampler(seed=seed),
        storage=storage,
        study_name=study_name,
        load_if_exists=storage is not None,
    )

    def objective(trial: optuna.Trial) -> tuple[float, float, float]:
        res = evaluate(suggest_config(trial, base, qtypes))
        s = res.summary()
        for k, v in s.items():
            trial.set_user_attr(k, v)
        return s["ndcg@10"], s["latency_p95_ms"], s["tokens_mean"]

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study


def _deep_copy(d: dict) -> dict:
    return {k: _deep_copy(v) if isinstance(v, dict) else v for k, v in d.items()}

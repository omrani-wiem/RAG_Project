"""Tests statistiques appariés pour comparer des configurations (Lot 4).

- bootstrap apparié : on rééchantillonne les requêtes (avec remise) et on mesure
  la différence moyenne B − A ; IC 95 % par percentiles ; p-valeur bilatérale ;
- correction de Holm-Bonferroni pour les comparaisons multiples.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class PairedResult:
    metric: str
    mean_a: float
    mean_b: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    p_adjusted: float | None = None
    significant: bool | None = None


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    metric: str = "",
) -> PairedResult:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("a et b doivent être des vecteurs appariés de même taille")
    diff = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_resamples, len(diff)))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    # p-valeur : bootstrap de la distribution centrée sous H0 (delta = 0)
    observed = diff.mean()
    centered = boot - observed
    p = (np.sum(np.abs(centered) >= abs(observed)) + 1) / (n_resamples + 1)
    return PairedResult(metric, float(a.mean()), float(b.mean()), float(observed), float(lo), float(hi), float(p))


def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> tuple[list[float], list[bool]]:
    """Renvoie les p-valeurs ajustées (step-down, monotones) et les décisions de rejet."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted.tolist(), (adjusted <= alpha).tolist()


def compare_many(
    baseline: dict[str, Sequence[float]],
    candidates: dict[str, dict[str, Sequence[float]]],
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> list[tuple[str, PairedResult]]:
    """Compare chaque configuration candidate à la baseline sur chaque métrique,
    puis applique Holm-Bonferroni sur l'ensemble de la famille de tests."""
    raw: list[tuple[str, PairedResult]] = []
    for name, per_metric in candidates.items():
        for metric, values in per_metric.items():
            raw.append((name, paired_bootstrap(baseline[metric], values, n_resamples, alpha, seed, metric)))
    adj, rej = holm_bonferroni([r.p_value for _, r in raw], alpha)
    return [
        (name, PairedResult(**{**r.__dict__, "p_adjusted": pa, "significant": s}))
        for (name, r), pa, s in zip(raw, adj, rej)
    ]


METRIC_NAMES = ("recall@10", "mrr", "ndcg@10")


def load_run_metrics(path: str | Path, ids: Sequence[str] | None = None) -> dict[str, list[float]]:
    """Charge un run sauvegardé (RunResult.save) en vecteurs par métrique, alignés
    sur `ids` (ou triés par identifiant de requête) pour un appariement correct."""
    rows = {r["id"]: r for r in json.loads(Path(path).read_text(encoding="utf-8"))["per_query"]}
    order = list(ids) if ids is not None else sorted(rows)
    return {m: [rows[q][m] for q in order] for m in METRIC_NAMES}


def common_query_ids(paths: Sequence[str | Path]) -> list[str]:
    sets = [{r["id"] for r in json.loads(Path(p).read_text(encoding="utf-8"))["per_query"]} for p in paths]
    return sorted(set.intersection(*sets)) if sets else []

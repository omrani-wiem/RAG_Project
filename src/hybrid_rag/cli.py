"""Ligne de commande : python -m hybrid_rag.cli <commande> ..."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

RESULTS = Path("results")


def _load_yaml(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def _engine(exp: dict | None = None):
    from .config import settings
    from .embeddings import build_embedder
    from .pipeline import HybridSearchEngine
    from .rerank import TEIReranker

    exp = exp or {}
    reranker = TEIReranker(settings.rerank_url) if exp.get("use_reranker", True) else None
    return HybridSearchEngine(build_embedder(exp.get("embed_provider"), exp.get("embed_model")), reranker)


def _queries(exp: dict, split: str) -> list[dict]:
    from .eval.splits import split_queries
    from .ingest import read_jsonl

    qs = list(read_jsonl(exp.get("queries", "data/sample/queries.jsonl")))
    return qs if split == "all" else split_queries(qs)[split]


def cmd_ingest(args) -> None:
    from . import db
    from .embeddings import build_embedder
    from .ingest import ingest, read_jsonl

    with db.connection() as conn:
        n = ingest(read_jsonl(args.corpus), build_embedder(args.provider, args.model), conn)
    print(f"{n} chunks ingérés")


def cmd_search(args) -> None:
    from .pipeline import SearchConfig

    cfg = SearchConfig.from_dict(_load_yaml(args.config).get("search", {}) if args.config else {})
    res = _engine({"use_reranker": not args.no_rerank}).search(args.query, args.groups.split(","), cfg)
    print(f"profil={res.profile}  tokens={res.context_tokens}  timings={ {k: round(v, 1) for k, v in res.timings_ms.items()} }")
    for i, c in enumerate(res.ranked, 1):
        print(f"{i:2d}. [{c.source_type}/{c.lang}] {c.title}  rrf={c.score:.4f}  canaux={c.channels}")
    if args.show_context:
        print("\n" + res.context_text)


def cmd_evaluate(args) -> None:
    from .eval.runner import run
    from .pipeline import SearchConfig

    exp = _load_yaml(args.config)
    res = run(_engine(exp), _queries(exp, args.split), SearchConfig.from_dict(exp.get("search", {})))
    out = RESULTS / f"{Path(args.config).stem}_{args.split}.json"
    res.save(out)
    print(json.dumps(res.summary(), indent=2))
    print(f"→ {out}")


def cmd_compare(args) -> None:
    """Compare des runs sauvegardés à une baseline (bootstrap apparié + Holm)."""
    from .eval.stats import common_query_ids, compare_many, load_run_metrics

    ids = common_query_ids([args.baseline, *args.runs])
    base = load_run_metrics(args.baseline, ids)
    cands = {Path(p).stem: load_run_metrics(p, ids) for p in args.runs}
    print(f"{'config':30s} {'métrique':10s} {'Δ':>8s} {'IC95%':>20s} {'p':>8s} {'p_holm':>8s} sig")
    for name, r in compare_many(base, cands, n_resamples=args.resamples):
        print(f"{name:30s} {r.metric:10s} {r.delta:+8.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}] "
              f"{r.p_value:8.4f} {r.p_adjusted:8.4f} {'*' if r.significant else ''}")


def cmd_optimize(args) -> None:
    from .eval.runner import run
    from .optim.pareto import knee_point, pareto_front
    from .optim.search import bayesian_search

    exp = _load_yaml(args.config)
    engine, train = _engine(exp), _queries(exp, "train")
    study = bayesian_search(lambda cfg: run(engine, train, cfg, warmup=0), exp.get("search", {}),
                            n_trials=args.trials or exp.get("n_trials", 50), seed=exp.get("seed", 42))
    done = [t for t in study.trials if t.user_attrs]  # essais terminés, indices alignés sur points
    points = [t.user_attrs for t in done]
    front = pareto_front(points)
    knee = knee_point(points, front)
    on_front = set(front)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{Path(args.config).stem}_pareto.json"
    out.write_text(json.dumps({
        "trials": [{"trial": t.number, "params": t.params, **points[i], "on_front": i in on_front}
                   for i, t in enumerate(done)],
        "front": [{"params": done[i].params, **points[i]} for i in front],
        "knee": {"params": done[knee].params, **points[knee]},
    }, indent=2), encoding="utf-8")
    print(f"{len(front)} points sur le front de Pareto ; genou : {points[knee]}\n→ {out}")


def cmd_hnsw_sweep(args) -> None:
    from .embeddings import build_embedder
    from .optim.hnsw_sweep import assign_selectivity_groups, sweep

    exp = _load_yaml(args.config) if args.config else {}
    assign_selectivity_groups()
    rows = sweep(build_embedder(exp.get("embed_provider")), [q["text"] for q in _queries(exp, "train")],
                 iterative_scan=args.iterative)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "hnsw_sweep.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for r in rows:
        print(r)


def cmd_bakeoff(args) -> None:
    from .embeddings import build_embedder
    from .ingest import read_jsonl
    from .optim.bakeoff import bakeoff_embedder, serialization_cost

    exp = _load_yaml(args.config)
    corpus = list(read_jsonl(exp["corpus"]))
    queries = list(read_jsonl(exp["queries"]))
    rows = [bakeoff_embedder(build_embedder(m["provider"], m.get("model")), corpus, queries) for m in exp["models"]]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "bakeoff.json").write_text(json.dumps(
        {"models": rows, "serialization_tokens": serialization_cost(corpus)}, indent=2), encoding="utf-8")
    for r in rows:
        print(json.dumps(r))
    print("sérialisation (tokens, top-5) :", serialization_cost(corpus))


def cmd_policy_latency(args) -> None:
    from .policy.offline import OfflinePolicy

    pol = OfflinePolicy.load(args.policy)
    t0 = time.perf_counter()
    for _ in range(1000):
        pol.choose(args.query)
    print(f"latence moyenne de décision : {(time.perf_counter() - t0):.3f} ms")


def main() -> None:
    p = argparse.ArgumentParser(prog="hybrid_rag")
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("ingest"); s.add_argument("corpus"); s.add_argument("--provider"); s.add_argument("--model")
    s.set_defaults(fn=cmd_ingest)

    s = sub.add_parser("search"); s.add_argument("query"); s.add_argument("--groups", default="all")
    s.add_argument("--config"); s.add_argument("--no-rerank", action="store_true")
    s.add_argument("--show-context", action="store_true"); s.set_defaults(fn=cmd_search)

    s = sub.add_parser("evaluate"); s.add_argument("config")
    s.add_argument("--split", default="val", choices=["train", "val", "test", "all"]); s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("compare"); s.add_argument("baseline"); s.add_argument("runs", nargs="+")
    s.add_argument("--resamples", type=int, default=10_000); s.set_defaults(fn=cmd_compare)

    s = sub.add_parser("optimize"); s.add_argument("config"); s.add_argument("--trials", type=int)
    s.set_defaults(fn=cmd_optimize)

    s = sub.add_parser("hnsw-sweep"); s.add_argument("--config"); s.add_argument("--iterative", action="store_true")
    s.set_defaults(fn=cmd_hnsw_sweep)

    s = sub.add_parser("bakeoff"); s.add_argument("config"); s.set_defaults(fn=cmd_bakeoff)

    s = sub.add_parser("policy-latency"); s.add_argument("policy"); s.add_argument("query")
    s.set_defaults(fn=cmd_policy_latency)

    sys.stdout.reconfigure(encoding="utf-8")  # consoles Windows (cp1252)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()

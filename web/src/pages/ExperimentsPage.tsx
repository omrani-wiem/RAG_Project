import { useEffect, useMemo, useState } from "react";
import type { BakeoffFile, Comparison, HnswRow, ParetoFile, ResultFile, RunFile } from "@client";
import { api, fmt } from "../api";
import { BarList } from "../charts/BarList";
import { ForestPlot } from "../charts/ForestPlot";
import { LineChart } from "../charts/LineChart";
import { ScatterChart, type ScatterPoint } from "../charts/ScatterChart";
import { ChartCard, Empty, StatTile } from "../components/ui";

const SERIES = ["var(--series-1)", "var(--series-2)", "var(--series-3)"];
const METRIC_LABEL: Record<string, string> = { "recall@10": "Recall@10", mrr: "MRR", "ndcg@10": "nDCG@10" };

export default function ExperimentsPage() {
  const [files, setFiles] = useState<ResultFile[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const reload = () => {
    setError(null);
    api.listResults().then(setFiles).catch((e: Error) => setError(e.message));
  };
  useEffect(reload, []);

  if (error) return <div className="card error">{error}</div>;
  if (!files) return <div className="card"><Empty>Chargement des résultats…</Empty></div>;

  const of = (kind: ResultFile["kind"]) => files.filter((f) => f.kind === kind);
  return (
    <>
      <div className="row" style={{ justifyContent: "space-between" }}>
        <p className="sub" style={{ margin: 0 }}>
          {files.length} fichier(s) dans <code>results/</code>, produits par la CLI.
        </p>
        <button className="btn small" onClick={reload}>Actualiser</button>
      </div>
      <RunsSection runs={of("run")} />
      <div className="grid-charts">
        <ParetoSection files={of("pareto")} />
        <HnswSection files={of("hnsw")} />
      </div>
      <BakeoffSection files={of("bakeoff")} />
    </>
  );
}

/* ------------------------------------------------------------ runs + stats */
function RunsSection({ runs }: { runs: ResultFile[] }) {
  const [baseline, setBaseline] = useState<string>("");
  const [selected, setSelected] = useState<string[]>([]);
  const [detail, setDetail] = useState<string>("");
  const [cmp, setCmp] = useState<Comparison[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const base = runs.find((r) => r.name.includes("baseline")) ?? runs[0];
    setBaseline(base?.name ?? "");
    setSelected(runs.filter((r) => r.name !== base?.name).map((r) => r.name));
    setDetail(base?.name ?? "");
  }, [runs]);

  async function compare() {
    setBusy(true);
    setError(null);
    try {
      setCmp(await api.compare(baseline, selected.filter((s) => s !== baseline)));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  if (runs.length === 0) {
    return (
      <section className="card">
        <h2>Runs d'évaluation</h2>
        <Empty>
          Aucun run. Exemple : <code>python -m hybrid_rag.cli evaluate experiments/configs/baseline.yaml --split val</code>
        </Empty>
      </section>
    );
  }

  return (
    <>
      <section className="card">
        <h2>Runs d'évaluation</h2>
        <p className="sub">Choisissez la référence et les configurations à comparer (bootstrap apparié + Holm-Bonferroni).</p>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Référence</th><th>Comparer</th><th>Run</th>
                <th className="num">Recall@10</th><th className="num">MRR</th><th className="num">nDCG@10</th>
                <th className="num">P50</th><th className="num">P95</th><th className="num">Tokens</th><th />
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => (
                <tr key={r.name} className={r.name === detail ? "selected" : undefined}>
                  <td><input type="radio" name="baseline" checked={baseline === r.name}
                    onChange={() => setBaseline(r.name)} aria-label={`Référence ${r.name}`} /></td>
                  <td><input type="checkbox" disabled={baseline === r.name}
                    checked={baseline !== r.name && selected.includes(r.name)} aria-label={`Comparer ${r.name}`}
                    onChange={(e) => setSelected((s) => e.target.checked ? [...s, r.name] : s.filter((x) => x !== r.name))} /></td>
                  <td>{r.name.replace(/\.json$/, "")}</td>
                  <td className="num">{fmt.num(r.summary?.["recall@10"] ?? NaN)}</td>
                  <td className="num">{fmt.num(r.summary?.mrr ?? NaN)}</td>
                  <td className="num">{fmt.num(r.summary?.["ndcg@10"] ?? NaN)}</td>
                  <td className="num">{r.summary ? fmt.ms(r.summary.latency_p50_ms) : "—"}</td>
                  <td className="num">{r.summary ? fmt.ms(r.summary.latency_p95_ms) : "—"}</td>
                  <td className="num">{r.summary ? fmt.int(r.summary.tokens_mean) : "—"}</td>
                  <td><button className="btn small" onClick={() => setDetail(r.name)}>Détail</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="row" style={{ marginTop: 12 }}>
          <button className="btn primary" onClick={compare}
            disabled={busy || !baseline || selected.filter((s) => s !== baseline).length === 0}>
            {busy ? "Bootstrap en cours (10 000 tirages)…" : "Comparer à la référence"}
          </button>
          {error && <span className="error">{error}</span>}
        </div>
      </section>

      {cmp && <ComparisonCard rows={cmp} baseline={baseline} />}
      {detail && <RunDetail name={detail} />}
    </>
  );
}

function ComparisonCard({ rows, baseline }: { rows: Comparison[]; baseline: string }) {
  return (
    <ChartCard
      title="Différences appariées vs la référence"
      subtitle={`Δ = configuration − ${baseline.replace(/\.json$/, "")}, IC 95 % bootstrap, significativité après correction de Holm-Bonferroni (α = 0,05) sur ${rows[0]?.n_queries ?? 0} requêtes communes`}
      table={
        <table>
          <thead>
            <tr><th>Configuration</th><th>Métrique</th><th className="num">Réf.</th><th className="num">Config.</th>
              <th className="num">Δ</th><th className="num">IC 95 %</th><th className="num">p</th><th className="num">p Holm</th><th>Décision</th></tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={`${r.config}-${r.metric}`}>
                <td>{r.config}</td><td>{METRIC_LABEL[r.metric] ?? r.metric}</td>
                <td className="num">{fmt.num(r.mean_a)}</td><td className="num">{fmt.num(r.mean_b)}</td>
                <td className="num">{fmt.signed(r.delta)}</td>
                <td className="num">[{fmt.signed(r.ci_low)}, {fmt.signed(r.ci_high)}]</td>
                <td className="num">{fmt.num(r.p_value, 4)}</td><td className="num">{fmt.num(r.p_adjusted, 4)}</td>
                <td>{r.significant ? <span className="sig">✓ significatif</span> : "non significatif"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      }
    >
      <ForestPlot
        rows={rows.map((r) => ({
          label: `${r.config} · ${METRIC_LABEL[r.metric] ?? r.metric}`,
          delta: r.delta, lo: r.ci_low, hi: r.ci_high, significant: r.significant,
          tip: [["Δ", fmt.signed(r.delta)], ["IC 95 %", `[${fmt.signed(r.ci_low)}, ${fmt.signed(r.ci_high)}]`],
            ["p ajustée (Holm)", fmt.num(r.p_adjusted, 4)]],
        }))}
      />
    </ChartCard>
  );
}

function RunDetail({ name }: { name: string }) {
  const [run, setRun] = useState<RunFile | null>(null);
  useEffect(() => {
    setRun(null);
    api.getResult<RunFile>(name).then(setRun).catch(() => setRun(null));
  }, [name]);

  const groups = useMemo(() => {
    if (!run) return [];
    const acc = new Map<string, { sum: number; n: number }>();
    for (const q of run.per_query) {
      const key = `${q.qtype ?? "?"} · ${q.lang ?? "?"}`;
      const g = acc.get(key) ?? { sum: 0, n: 0 };
      acc.set(key, { sum: g.sum + q["ndcg@10"], n: g.n + 1 });
    }
    return [...acc.entries()]
      .map(([label, g]) => ({ label, mean: g.sum / g.n, n: g.n }))
      .sort((a, b) => b.mean - a.mean);
  }, [run]);

  if (!run) return null;
  const s = run.summary;
  return (
    <>
      <div className="grid-auto">
        <StatTile label="nDCG@10" value={fmt.num(s["ndcg@10"])} hint={name.replace(/\.json$/, "")} />
        <StatTile label="Recall@10" value={fmt.num(s["recall@10"])} />
        <StatTile label="MRR" value={fmt.num(s.mrr)} />
        <StatTile label="Latence P95" value={fmt.ms(s.latency_p95_ms)} hint={`P50 : ${fmt.ms(s.latency_p50_ms)}`} />
        <StatTile label="Tokens moyens" value={fmt.int(s.tokens_mean)} />
      </div>
      <ChartCard
        title="nDCG@10 par type de requête et langue"
        subtitle={`${run.per_query.length} requêtes : moyenne par tranche`}
        table={
          <table>
            <thead><tr><th>Tranche</th><th className="num">Requêtes</th><th className="num">nDCG@10</th></tr></thead>
            <tbody>{groups.map((g) => (
              <tr key={g.label}><td>{g.label}</td><td className="num">{g.n}</td><td className="num">{fmt.num(g.mean)}</td></tr>
            ))}</tbody>
          </table>
        }
      >
        <BarList labelWidth={150} items={groups.map((g) => ({
          label: g.label, value: g.mean, display: fmt.num(g.mean, 2),
          tip: [["nDCG@10", fmt.num(g.mean)], ["Requêtes", String(g.n)]],
        }))} />
      </ChartCard>
    </>
  );
}

/* ------------------------------------------------------------------ Pareto */
function ParetoSection({ files }: { files: ResultFile[] }) {
  const [name, setName] = useState(files[0]?.name ?? "");
  const [data, setData] = useState<ParetoFile | null>(null);
  const [axis, setAxis] = useState<"latency_p95_ms" | "tokens_mean">("latency_p95_ms");

  useEffect(() => {
    if (name) api.getResult<ParetoFile>(name).then(setData).catch(() => setData(null));
  }, [name]);

  if (files.length === 0) {
    return (
      <section className="card">
        <h2>Front de Pareto</h2>
        <Empty>Aucune optimisation. Lancez <code>python -m hybrid_rag.cli optimize experiments/configs/optuna_rrf.yaml</code></Empty>
      </section>
    );
  }

  const trials = data?.trials ?? data?.front.map((p, i) => ({ ...p, trial: i, on_front: true })) ?? [];
  const knee = data?.knee;
  const isKnee = (p: (typeof trials)[number]) =>
    !!knee && p["ndcg@10"] === knee["ndcg@10"] && p.latency_p95_ms === knee.latency_p95_ms && p.tokens_mean === knee.tokens_mean;
  // Front 2D de la projection affichée (coût ↓, nDCG ↑) : le front à 3 objectifs ne se lit pas en 2D.
  const front2d = new Set<number>();
  let best = -Infinity;
  for (const p of [...trials].sort((a, b) => a[axis] - b[axis] || b["ndcg@10"] - a["ndcg@10"])) {
    if (p["ndcg@10"] > best) {
      front2d.add(p.trial);
      best = p["ndcg@10"];
    }
  }
  const points: ScatterPoint[] = trials.map((p) => ({
    id: String(p.trial),
    x: p[axis],
    y: p["ndcg@10"],
    onFront: front2d.has(p.trial),
    label: isKnee(p) ? "Genou (compromis retenu)" : undefined,
    tip: [["nDCG@10", fmt.num(p["ndcg@10"])], ["Latence P95", fmt.ms(p.latency_p95_ms)],
      ["Tokens", fmt.int(p.tokens_mean)], ["Front 3 objectifs", p.on_front ? "oui" : "non"]],
  }));

  return (
    <ChartCard
      title="Front de Pareto : qualité vs coût"
      subtitle="Chaque point est un essai Optuna (NSGA-II). La ligne relie le front des deux axes affichés ; le front à 3 objectifs est indiqué au survol"
      actions={
        <>
          {files.length > 1 && (
            <select className="btn small" value={name} onChange={(e) => setName(e.target.value)}>
              {files.map((f) => <option key={f.name}>{f.name}</option>)}
            </select>
          )}
          <select className="btn small" value={axis} onChange={(e) => setAxis(e.target.value as typeof axis)}
            aria-label="Axe horizontal">
            <option value="latency_p95_ms">vs latence P95</option>
            <option value="tokens_mean">vs tokens</option>
          </select>
        </>
      }
      table={
        <table>
          <thead><tr><th>Essai</th><th className="num">nDCG@10</th><th className="num">P95</th><th className="num">Tokens</th><th>Front 3 obj.</th></tr></thead>
          <tbody>{trials.map((p) => (
            <tr key={p.trial}><td>{p.trial}{isKnee(p) ? " (genou)" : ""}</td><td className="num">{fmt.num(p["ndcg@10"])}</td>
              <td className="num">{fmt.ms(p.latency_p95_ms)}</td><td className="num">{fmt.int(p.tokens_mean)}</td>
              <td>{p.on_front ? "✓" : ""}</td></tr>
          ))}</tbody>
        </table>
      }
    >
      {points.length ? (
        <ScatterChart points={points} yLabel="nDCG@10"
          xLabel={axis === "latency_p95_ms" ? "Latence P95 (ms)" : "Tokens moyens du contexte"} />
      ) : <Empty>Chargement…</Empty>}
      {knee && (
        <p className="sub" style={{ marginTop: 8 }}>
          Paramètres du genou : {Object.entries(knee.params).slice(0, 6)
            .map(([k, v]) => `${k} = ${typeof v === "number" ? +v.toFixed(3) : v}`).join(" · ")}
          {Object.keys(knee.params).length > 6 ? " …" : ""}
        </p>
      )}
    </ChartCard>
  );
}

/* ------------------------------------------------------------- HNSW × RLS */
function HnswSection({ files }: { files: ResultFile[] }) {
  const [rows, setRows] = useState<HnswRow[] | null>(null);
  const [metric, setMetric] = useState<"recall@k" | "latency_p95_ms">("recall@k");
  useEffect(() => {
    if (files[0]) api.getResult<HnswRow[]>(files[0].name).then(setRows).catch(() => setRows(null));
  }, [files]);

  if (files.length === 0) {
    return (
      <section className="card">
        <h2>ef_search sous sélectivité RLS</h2>
        <Empty>Aucun balayage. Lancez <code>python -m hybrid_rag.cli hnsw-sweep</code></Empty>
      </section>
    );
  }

  const sels = [...new Set((rows ?? []).map((r) => r.selectivity))].sort((a, b) => a - b).slice(0, 3);
  const series = sels.map((s, i) => ({
    name: `${fmt.pct(s)} visibles`,
    color: SERIES[i],
    points: (rows ?? []).filter((r) => r.selectivity === s).map((r) => ({ x: r.ef_search, y: r[metric] })),
  }));

  return (
    <ChartCard
      title="ef_search sous sélectivité RLS"
      subtitle={metric === "recall@k"
        ? "Rappel du canal dense par rapport à une recherche exacte, selon la part des chunks visibles"
        : "Latence P95 du canal dense selon ef_search"}
      actions={
        <select className="btn small" value={metric} onChange={(e) => setMetric(e.target.value as typeof metric)}
          aria-label="Mesure">
          <option value="recall@k">Rappel</option>
          <option value="latency_p95_ms">Latence P95</option>
        </select>
      }
      table={
        <table>
          <thead><tr><th className="num">Sélectivité</th><th className="num">ef_search</th><th className="num">Rappel</th>
            <th className="num">Voisins renvoyés</th><th className="num">P95</th></tr></thead>
          <tbody>{(rows ?? []).map((r) => (
            <tr key={`${r.selectivity}-${r.ef_search}`}><td className="num">{fmt.pct(r.selectivity)}</td>
              <td className="num">{r.ef_search}</td><td className="num">{fmt.num(r["recall@k"])}</td>
              <td className="num">{fmt.num(r.returned_mean, 1)}</td><td className="num">{fmt.ms(r.latency_p95_ms)}</td></tr>
          ))}</tbody>
        </table>
      }
    >
      {rows ? (
        <LineChart series={series} logX xLabel="hnsw.ef_search"
          yLabel={metric === "recall@k" ? "Rappel@k" : "Latence P95 (ms)"}
          formatY={metric === "recall@k" ? (v) => v.toFixed(2) : (v) => `${Math.round(v)}`} />
      ) : <Empty>Chargement…</Empty>}
    </ChartCard>
  );
}

/* ----------------------------------------------------------------- bake-off */
function BakeoffSection({ files }: { files: ResultFile[] }) {
  const [data, setData] = useState<BakeoffFile | null>(null);
  useEffect(() => {
    if (files[0]) api.getResult<BakeoffFile>(files[0].name).then(setData).catch(() => setData(null));
  }, [files]);

  if (files.length === 0) {
    return (
      <section className="card">
        <h2>Bake-off des embeddings</h2>
        <Empty>Aucun bake-off. Lancez <code>python -m hybrid_rag.cli bakeoff experiments/configs/bakeoff.yaml</code></Empty>
      </section>
    );
  }
  if (!data) return null;

  const slices = ["all", "fr", "en", "ar", "code"];
  const sliceLabel: Record<string, string> = { all: "Global", fr: "FR", en: "EN", ar: "AR", code: "Code" };
  const ser = data.serialization_tokens;
  return (
    <section className="card">
      <h2>Bake-off des embeddings</h2>
      <p className="sub">nDCG@10 par langue (classement cosinus seul, sans fusion) et coût des formats MCP.</p>
      <div className="table-wrap">
        <table>
          <thead>
            <tr><th>Modèle</th>{slices.map((s) => <th className="num" key={s}>{sliceLabel[s]}</th>)}
              <th className="num">Docs/s</th></tr>
          </thead>
          <tbody>
            {data.models.map((m) => (
              <tr key={m.model}>
                <td>{m.model}</td>
                {slices.map((s) => {
                  const v = m[`${s}/ndcg@10`];
                  return <td className="num" key={s}>{typeof v === "number" ? fmt.num(v) : "—"}</td>;
                })}
                <td className="num">{fmt.int(m.docs_per_s)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {ser && (
        <div className="grid-auto" style={{ marginTop: 14 }}>
          <StatTile label="Sérialisation structurée (JSON)" value={`${fmt.int(ser.structured)} tokens`} hint="Top-5 passages" />
          <StatTile label="Sérialisation mixte (Markdown)" value={`${fmt.int(ser.mixed)} tokens`}
            hint={ser.structured ? `${fmt.signed((ser.mixed / ser.structured - 1) * 100, 0)} % vs JSON` : undefined} />
        </div>
      )}
    </section>
  );
}

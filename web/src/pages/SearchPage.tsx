import { useState } from "react";
import type { Channel, SearchConfig, SearchResponse } from "@client";
import { api, fmt } from "../api";
import { BarList } from "../charts/BarList";
import { ChartCard, Empty, StatTile } from "../components/ui";

const EXAMPLES: Array<{ text: string; groups: string }> = [
  { text: "comment fonctionne la sécurité au niveau des lignes ?", groups: "eng" },
  { text: "reciprocal_rank_fusion function implementation", groups: "eng" },
  { text: "who owns HNSW tuning?", groups: "eng" },
  { text: "كيف يتم تصفية المستندات حسب الصلاحيات", groups: "all" },
  { text: "quelle décision a été prise en réunion sur le reranking ?", groups: "eng,product" },
];

const STAGES: Array<[string, string]> = [
  ["embed", "Embedding requête"],
  ["channels", "4 canaux (sous RLS)"],
  ["fusion", "Fusion RRF"],
  ["rerank", "Cross-Encoder"],
  ["mmr_budget", "MMR + budget"],
];

const CHANNEL_LABEL: Record<Channel, string> = {
  structural: "Structurel",
  lexical: "BM25",
  dense: "Dense",
  graph: "Graphe",
};

export default function SearchPage() {
  const [query, setQuery] = useState(EXAMPLES[0].text);
  const [groups, setGroups] = useState("eng");
  const [rerank, setRerank] = useState(true);
  const [adaptive, setAdaptive] = useState(true);
  const [efAuto, setEfAuto] = useState(false);
  const [mmrLambda, setMmrLambda] = useState(0.7);
  const [budget, setBudget] = useState(2000);
  const [compiler, setCompiler] = useState<NonNullable<SearchConfig["compiler"]>>("greedy");
  const [serialization, setSerialization] = useState<NonNullable<SearchConfig["serialization"]>>("mixed");
  const [res, setRes] = useState<SearchResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  async function run(e?: React.FormEvent) {
    e?.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const config: SearchConfig = {
        rerank_top_k: rerank ? 30 : 0,
        adaptive_routing: adaptive,
        ef_search_auto: efAuto,
        mmr_lambda: mmrLambda,
        token_budget: budget,
        compiler,
        serialization,
      };
      const groupList = groups.split(",").map((g) => g.trim()).filter(Boolean);
      setRes(await api.search(query, groupList, config));
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="grid-2">
      <form className="card" onSubmit={run}>
        <h2>Requête</h2>
        <p className="sub">FR · EN · AR · code. Les groupes définissent les ACL appliquées par la RLS.</p>
        <label className="field">
          <span>Texte</span>
          <textarea rows={3} value={query} onChange={(e) => setQuery(e.target.value)} dir="auto" />
        </label>
        <label className="field">
          <span>Groupes de l'utilisateur (séparés par des virgules)</span>
          <input type="text" value={groups} onChange={(e) => setGroups(e.target.value)} />
        </label>
        <label className="check">
          <input type="checkbox" checked={adaptive} onChange={(e) => setAdaptive(e.target.checked)} />
          Routage adaptatif des poids RRF
        </label>
        <label className="check">
          <input type="checkbox" checked={rerank} onChange={(e) => setRerank(e.target.checked)} />
          Reranking Cross-Encoder (Top-30, budget 800 ms)
        </label>
        <label className="check">
          <input type="checkbox" checked={efAuto} onChange={(e) => setEfAuto(e.target.checked)} />
          ef_search dynamique selon la sélectivité RLS
        </label>
        <label className="field">
          <span>λ MMR : {mmrLambda.toFixed(2)} {mmrLambda >= 1 ? "(désactivé)" : ""}</span>
          <input type="range" min={0.3} max={1} step={0.05} value={mmrLambda}
            onChange={(e) => setMmrLambda(+e.target.value)} />
        </label>
        <label className="field">
          <span>Budget de tokens</span>
          <select value={budget} onChange={(e) => setBudget(+e.target.value)}>
            {[500, 1000, 2000, 4000].map((b) => <option key={b} value={b}>{fmt.int(b)}</option>)}
          </select>
        </label>
        <label className="field">
          <span>Compilation du contexte</span>
          <select value={compiler} onChange={(e) => setCompiler(e.target.value as typeof compiler)}>
            <option value="greedy">Gloutonne (ordre de rang)</option>
            <option value="density">Gloutonne (densité)</option>
            <option value="dp">Exacte (programmation dynamique)</option>
          </select>
        </label>
        <label className="field">
          <span>Sérialisation MCP</span>
          <select value={serialization} onChange={(e) => setSerialization(e.target.value as typeof serialization)}>
            <option value="mixed">Mixte (Markdown)</option>
            <option value="structured">Structurée (JSON)</option>
          </select>
        </label>
        <button className="btn primary" type="submit" disabled={loading || !query.trim()}>
          {loading ? "Recherche…" : "Rechercher"}
        </button>
        <p className="sub" style={{ marginTop: 16 }}>Exemples</p>
        <div className="row">
          {EXAMPLES.map((ex) => (
            <button type="button" key={ex.text} className="chip example" dir="auto"
              onClick={() => { setQuery(ex.text); setGroups(ex.groups); }}>
              {ex.text.length > 34 ? `${ex.text.slice(0, 34)}…` : ex.text}
            </button>
          ))}
        </div>
      </form>

      <div style={{ display: "grid", gap: 20 }}>
        {error && <div className="card error">{error}</div>}
        {!res && !error && (
          <div className="card">
            <Empty>
              Lancez une recherche. Il faut que PostgreSQL soit démarré et le corpus ingéré :{" "}
              <code>python -m hybrid_rag.cli ingest data/sample/corpus.jsonl</code>
            </Empty>
          </div>
        )}
        {res && <Results res={res} budget={budget} />}
      </div>
    </div>
  );
}

function Results({ res, budget }: { res: SearchResponse; budget: number }) {
  const inContext = res.hits.filter((h) => h.in_context).length;
  const [qtype, lang] = res.profile.split(":");
  return (
    <>
      <div className="grid-auto">
        <StatTile label="Latence totale" value={fmt.ms(res.timings_ms.total ?? 0)} />
        <StatTile label="Profil de requête" value={qtype} hint={`langue : ${lang}`} />
        <StatTile label="Tokens du contexte" value={fmt.int(res.context_tokens)} hint={`budget : ${fmt.int(budget)}`} />
        <StatTile label="Passages dans le contexte" value={`${inContext} / ${res.hits.length}`} />
      </div>

      <ChartCard
        title="Latence par étape"
        subtitle="Temps passé dans chaque étape du pipeline, en millisecondes"
        table={
          <table>
            <thead><tr><th>Étape</th><th className="num">ms</th></tr></thead>
            <tbody>
              {STAGES.map(([k, label]) => (
                <tr key={k}><td>{label}</td><td className="num">{fmt.num(res.timings_ms[k] ?? 0, 1)}</td></tr>
              ))}
            </tbody>
          </table>
        }
      >
        <BarList labelWidth={150}
          items={STAGES.map(([k, label]) => ({ label, value: res.timings_ms[k] ?? 0, display: fmt.ms(res.timings_ms[k] ?? 0) }))} />
      </ChartCard>

      <section className="card">
        <h2>Résultats classés</h2>
        <p className="sub">Rang de chaque passage dans les canaux qui l'ont trouvé, avant fusion RRF.</p>
        {res.hits.length === 0 ? (
          <Empty>Aucun résultat visible pour ces groupes (la RLS filtre peut-être tout).</Empty>
        ) : (
          <div className="hits">
            {res.hits.map((h, i) => (
              <article className="hit" key={h.chunk_id}>
                <div className="hit-head">
                  <span className="hit-rank">{i + 1}</span>
                  <span className="hit-title" dir="auto">{h.title}</span>
                  <span className="chip">{h.source_type} · {h.lang}</span>
                  {(Object.entries(h.channels) as Array<[Channel, number]>).map(([c, r]) => (
                    <span className="chip strong" key={c}>{CHANNEL_LABEL[c]} #{r}</span>
                  ))}
                  <span className="chip">RRF {h.score.toFixed(4)}</span>
                  {h.rerank_score !== null && <span className="chip">CE {h.rerank_score.toFixed(2)}</span>}
                  <span className="chip">{h.n_tokens} tokens</span>
                  {h.in_context && <span className="chip in-context">✓ dans le contexte</span>}
                </div>
                <p className="hit-snippet" dir="auto">{h.snippet}</p>
              </article>
            ))}
          </div>
        )}
      </section>

      <section className="card">
        <h2>Contexte compilé</h2>
        <p className="sub">Ce qui serait envoyé au LLM via MCP : {fmt.int(res.context_tokens)} tokens.</p>
        <pre className="context" dir="auto">{res.context || "(vide)"}</pre>
      </section>
    </>
  );
}

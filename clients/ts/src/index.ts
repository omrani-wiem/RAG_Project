export type Channel = "structural" | "lexical" | "dense" | "graph";
export type Compiler = "greedy" | "density" | "dp";
export type Serialization = "mixed" | "structured";

export interface SearchConfig {
  channel_k?: number;
  rrf_k?: number;
  weights?: Record<string, Partial<Record<Channel, number>>>;
  source_boost?: Partial<Record<"code" | "doc" | "meeting", number>>;
  adaptive_routing?: boolean;
  ef_search?: number;
  ef_search_auto?: boolean;
  rerank_top_k?: number;
  rerank_budget_ms?: number;
  mmr_lambda?: number;
  token_budget?: number;
  compiler?: Compiler;
  serialization?: Serialization;
  final_k?: number;
}

export interface SearchHit {
  chunk_id: number;
  title: string;
  source_type: "code" | "doc" | "meeting";
  lang: string;
  score: number;
  rerank_score: number | null;
  channels: Partial<Record<Channel, number>>;
  n_tokens: number;
  in_context: boolean;
  snippet: string;
}

export interface SearchResponse {
  profile: string;
  hits: SearchHit[];
  context: string;
  context_tokens: number;
  timings_ms: Record<string, number>;
}

export type ResultKind = "run" | "pareto" | "bakeoff" | "hnsw" | "other";

export interface RunSummary {
  "recall@10": number;
  mrr: number;
  "ndcg@10": number;
  latency_p50_ms: number;
  latency_p95_ms: number;
  tokens_mean: number;
}

export interface ResultFile {
  name: string;
  kind: ResultKind;
  summary: RunSummary | null;
}

export interface QueryRow {
  id: string;
  qtype: string | null;
  lang: string | null;
  profile: string;
  "recall@10": number;
  mrr: number;
  "ndcg@10": number;
  latency_ms: number;
  tokens: number;
}

export interface RunFile {
  config: SearchConfig;
  summary: RunSummary;
  per_query: QueryRow[];
}

export interface ParetoPoint extends RunSummary {
  params: Record<string, number | string>;
}

export interface ParetoTrial extends ParetoPoint {
  trial: number;
  on_front: boolean;
}

export interface ParetoFile {
  trials?: ParetoTrial[]; // absent dans les fichiers produits avant cette version
  front: ParetoPoint[];
  knee: ParetoPoint;
}

export interface HnswRow {
  selectivity: number;
  ef_search: number;
  iterative_scan: boolean;
  "recall@k": number;
  returned_mean: number;
  latency_p95_ms: number;
}

export interface BakeoffFile {
  models: Array<{ model: string; docs_per_s: number } & Record<string, number | string>>;
  serialization_tokens: Record<string, number>;
}

export interface Comparison {
  config: string;
  n_queries: number;
  metric: string;
  mean_a: number;
  mean_b: number;
  delta: number;
  ci_low: number;
  ci_high: number;
  p_value: number;
  p_adjusted: number;
  significant: boolean;
}

export class HybridRagClient {
  constructor(private readonly baseUrl = "http://localhost:8000", private readonly timeoutMs = 5000) {}

  private async request<T>(path: string, body?: unknown, timeoutMs = this.timeoutMs): Promise<T> {
    const res = await fetch(`${this.baseUrl}${path}`, {
      method: body === undefined ? "GET" : "POST",
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: AbortSignal.timeout(timeoutMs),
    });
    if (!res.ok) {
      let detail = await res.text();
      try {
        detail = JSON.parse(detail).detail ?? detail;
      } catch {
        /* réponse non JSON */
      }
      throw new Error(`${path} (${res.status}) : ${detail}`);
    }
    return (await res.json()) as T;
  }

  search(query: string, groups: string[] = ["all"], config: SearchConfig = {}): Promise<SearchResponse> {
    return this.request("/search", { query, groups, config });
  }

  listResults(): Promise<ResultFile[]> {
    return this.request("/results");
  }

  getResult<T = unknown>(name: string): Promise<T> {
    return this.request(`/results/${encodeURIComponent(name)}`);
  }

  compare(baseline: string, runs: string[], resamples = 10_000): Promise<Comparison[]> {
    return this.request("/compare", { baseline, runs, resamples }, 60_000);
  }

  async health(): Promise<boolean> {
    try {
      const res = await fetch(`${this.baseUrl}/health`, { signal: AbortSignal.timeout(1000) });
      return res.ok;
    } catch {
      return false;
    }
  }
}

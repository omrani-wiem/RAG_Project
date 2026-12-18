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
}

export interface SearchResponse {
  profile: string;
  hits: SearchHit[];
  context: string;
  context_tokens: number;
  timings_ms: Record<string, number>;
}

export class HybridRagClient {
  constructor(private readonly baseUrl = "http://localhost:8000", private readonly timeoutMs = 5000) {}

  async search(query: string, groups: string[] = ["all"], config: SearchConfig = {}): Promise<SearchResponse> {
    const res = await fetch(`${this.baseUrl}/search`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, groups, config }),
      signal: AbortSignal.timeout(this.timeoutMs),
    });
    if (!res.ok) {
      throw new Error(`Recherche échouée (${res.status}) : ${await res.text()}`);
    }
    return (await res.json()) as SearchResponse;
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

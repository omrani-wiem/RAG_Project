import { HybridRagClient } from "@client";

// En développement, Vite redirige /api vers l'API FastAPI (voir vite.config.ts).
export const api = new HybridRagClient(import.meta.env.VITE_API_URL ?? "/api", 20_000);

export const fmt = {
  num: (v: number, digits = 3) => (Number.isFinite(v) ? v.toFixed(digits) : "—"),
  ms: (v: number) => (v >= 100 ? `${Math.round(v)} ms` : `${v.toFixed(1)} ms`),
  int: (v: number) => Math.round(v).toLocaleString("fr-FR"),
  signed: (v: number, digits = 3) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(digits)}`,
  pct: (v: number) => `${Math.round(v * 100)} %`,
};

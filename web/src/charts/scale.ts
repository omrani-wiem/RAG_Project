export type Scale = ((v: number) => number) & { ticks: number[] };

/** Graduations « propres » (1, 2, 5 × 10^n). */
export function niceTicks(min: number, max: number, count = 5): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [0];
  if (min === max) {
    const pad = Math.abs(min) * 0.1 || 1;
    min -= pad;
    max += pad;
  }
  const raw = (max - min) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? 10 * mag;
  const start = Math.floor(min / step) * step;
  const out: number[] = [];
  for (let v = start; v <= max + step * 0.5; v += step) out.push(Number(v.toFixed(10)));
  return out;
}

export function linear(domain: [number, number], range: [number, number], count = 5, nice = true): Scale {
  const ticks = nice ? niceTicks(domain[0], domain[1], count) : [domain[0], domain[1]];
  const d0 = nice ? Math.min(ticks[0], domain[0]) : domain[0];
  const d1 = nice ? Math.max(ticks[ticks.length - 1], domain[1]) : domain[1];
  const span = d1 - d0 || 1;
  const f = ((v: number) => range[0] + ((v - d0) / span) * (range[1] - range[0])) as Scale;
  f.ticks = ticks.filter((t) => t >= d0 && t <= d1);
  return f;
}

/** Échelle log2 pour ef_search (20, 40, 80, ...). */
export function log2(domain: [number, number], range: [number, number], ticks: number[]): Scale {
  const [a, b] = domain.map(Math.log2);
  const f = ((v: number) => range[0] + ((Math.log2(v) - a) / (b - a || 1)) * (range[1] - range[0])) as Scale;
  f.ticks = ticks;
  return f;
}

export function extent(values: number[]): [number, number] {
  return [Math.min(...values), Math.max(...values)];
}

export const compact = (v: number) =>
  Math.abs(v) >= 10_000 ? `${Math.round(v / 1000)}K` : Math.abs(v) >= 1000 ? v.toLocaleString("fr-FR") : `${+v.toFixed(3)}`;

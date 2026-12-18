import { useState } from "react";
import { Tooltip, useWidth, type TooltipState } from "../components/ui";
import { linear } from "./scale";

export interface ForestRow {
  label: string;
  delta: number;
  lo: number;
  hi: number;
  significant: boolean;
  tip: Array<[string, string]>;
}

const ROW = 30;
const M = { top: 8, bottom: 30, left: 230, right: 110 };

/** Différences appariées avec IC 95 % ; la ligne pointillée marque Δ = 0. */
export function ForestPlot({ rows }: { rows: ForestRow[] }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [tip, setTip] = useState<TooltipState | null>(null);
  const lim = Math.max(0.01, ...rows.flatMap((r) => [Math.abs(r.lo), Math.abs(r.hi)]));
  const x = linear([-lim, lim], [M.left, width - M.right], 4);
  const height = M.top + rows.length * ROW + M.bottom;
  const bottom = height - M.bottom;

  return (
    <div className="chart" ref={ref} onMouseLeave={() => setTip(null)}>
      <svg width={width} height={height} role="img" aria-label="Différences et intervalles de confiance">
        {x.ticks.map((t) => (
          <g key={t}>
            <line className="grid" x1={x(t)} x2={x(t)} y1={M.top} y2={bottom} />
            <text x={x(t)} y={bottom + 16} textAnchor="middle">{t > 0 ? `+${t}` : t}</text>
          </g>
        ))}
        <line className="ref" x1={x(0)} x2={x(0)} y1={M.top} y2={bottom} />
        <text x={x(0)} y={height - 2} textAnchor="middle">Δ = 0 (aucun effet)</text>
        {rows.map((r, i) => {
          const cy = M.top + i * ROW + ROW / 2;
          return (
            <g key={r.label}
              onMouseMove={(e) => {
                const box = (e.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect();
                setTip({ x: e.clientX - box.left, y: e.clientY - box.top, title: r.label, rows: r.tip });
              }}>
              <rect x={0} y={cy - ROW / 2} width={width} height={ROW} fill="transparent" />
              <text x={M.left - 12} y={cy + 4} textAnchor="end" className="label-strong">{r.label}</text>
              <line x1={x(r.lo)} x2={x(r.hi)} y1={cy} y2={cy} stroke="var(--series-1)" strokeWidth={2} strokeLinecap="round" />
              <circle cx={x(r.delta)} cy={cy} r={5} fill="var(--series-1)" stroke="var(--surface-1)" strokeWidth={2} />
              <text x={width - M.right + 10} y={cy + 4} className={r.significant ? "label-strong" : undefined}>
                {r.significant ? "✓ significatif" : "n.s."}
              </text>
            </g>
          );
        })}
      </svg>
      <Tooltip tip={tip} width={width} />
    </div>
  );
}

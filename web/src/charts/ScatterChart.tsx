import { useState } from "react";
import { Tooltip, useWidth, type TooltipState } from "../components/ui";
import { compact, extent, linear } from "./scale";

export interface ScatterPoint {
  id: string;
  x: number;
  y: number;
  onFront: boolean;
  label?: string; // étiquette directe (sélective : le point genou)
  tip: Array<[string, string]>;
}

const M = { top: 16, right: 24, bottom: 40, left: 52 };
const HEIGHT = 320;

/** Nuage Qualité × coût : points du front (série 1) reliés en escalier, essais dominés en gris. */
export function ScatterChart({ points, xLabel, yLabel }: { points: ScatterPoint[]; xLabel: string; yLabel: string }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [tip, setTip] = useState<TooltipState | null>(null);
  const [hover, setHover] = useState<string | null>(null);
  const x = linear(extent(points.map((p) => p.x)), [M.left, width - M.right]);
  const y = linear(extent(points.map((p) => p.y)), [HEIGHT - M.bottom, M.top]);
  const front = points.filter((p) => p.onFront).sort((a, b) => a.x - b.x);
  const ordered = [...points.filter((p) => !p.onFront), ...front]; // le front par-dessus

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const mx = e.clientX - box.left;
    const my = e.clientY - box.top;
    let best: ScatterPoint | null = null;
    let bestD = 18 ** 2; // cible plus grande que le marqueur
    for (const p of points) {
      const d = (x(p.x) - mx) ** 2 + (y(p.y) - my) ** 2;
      if (d < bestD) [best, bestD] = [p, d];
    }
    setHover(best?.id ?? null);
    setTip(best ? { x: x(best.x), y: y(best.y), title: best.label ?? `Essai ${best.id}`, rows: best.tip } : null);
  };

  return (
    <div className="chart" ref={ref}>
      <div className="legend">
        <span><i style={{ background: "var(--series-1)" }} />Front de Pareto</span>
        <span><i style={{ background: "var(--neutral-mark)" }} />Essais dominés</span>
      </div>
      <svg width={width} height={HEIGHT} onMouseMove={onMove} onMouseLeave={() => { setTip(null); setHover(null); }}
        role="img" aria-label={`${yLabel} en fonction de ${xLabel}`}>
        {y.ticks.map((t) => (
          <g key={`y${t}`}>
            <line className="grid" x1={M.left} x2={width - M.right} y1={y(t)} y2={y(t)} />
            <text x={M.left - 8} y={y(t) + 4} textAnchor="end">{compact(t)}</text>
          </g>
        ))}
        {x.ticks.map((t) => (
          <text key={`x${t}`} x={x(t)} y={HEIGHT - M.bottom + 16} textAnchor="middle">{compact(t)}</text>
        ))}
        <line className="axis" x1={M.left} x2={width - M.right} y1={HEIGHT - M.bottom} y2={HEIGHT - M.bottom} />
        <text x={(M.left + width - M.right) / 2} y={HEIGHT - 6} textAnchor="middle">{xLabel}</text>
        <text transform={`translate(12 ${(M.top + HEIGHT - M.bottom) / 2}) rotate(-90)`} textAnchor="middle">{yLabel}</text>

        {front.length > 1 && (
          <polyline fill="none" stroke="var(--series-1)" strokeWidth={2} strokeLinejoin="round" strokeLinecap="round"
            points={front.flatMap((p, i) => i === 0 ? [`${x(p.x)},${y(p.y)}`]
              : [`${x(p.x)},${y(front[i - 1].y)}`, `${x(p.x)},${y(p.y)}`]).join(" ")} />
        )}
        {ordered.map((p) => (
          <circle key={p.id} cx={x(p.x)} cy={y(p.y)} r={hover === p.id ? 6.5 : 5}
            fill={p.onFront ? "var(--series-1)" : "var(--neutral-mark)"}
            stroke="var(--surface-1)" strokeWidth={2} />
        ))}
        {points.filter((p) => p.label).map((p) => (
          <circle key={`r${p.id}`} cx={x(p.x)} cy={y(p.y)} r={9} fill="none" stroke="var(--text-primary)" strokeWidth={1.5} />
        ))}
        {points.filter((p) => p.label).map((p) => (
          <text key={`l${p.id}`} x={x(p.x) + 10} y={y(p.y) - 12} className="label-strong halo">{p.label}</text>
        ))}
      </svg>
      <Tooltip tip={tip} width={width} />
    </div>
  );
}

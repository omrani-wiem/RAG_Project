import { useState } from "react";
import { Tooltip, useWidth, type TooltipState } from "../components/ui";
import { compact, extent, linear, log2 } from "./scale";

export interface LineSeries {
  name: string;
  color: string; // var(--series-n), dans l'ordre fixe des emplacements
  points: Array<{ x: number; y: number }>;
}

const M = { top: 16, right: 90, bottom: 40, left: 52 };
const HEIGHT = 300;

/** Courbes multi-séries avec réticule, info-bulle et étiquettes en bout de ligne. */
export function LineChart({
  series,
  xLabel,
  yLabel,
  logX = false,
  formatY = compact,
}: {
  series: LineSeries[];
  xLabel: string;
  yLabel: string;
  logX?: boolean;
  formatY?: (v: number) => string;
}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [tip, setTip] = useState<TooltipState | null>(null);
  const [cross, setCross] = useState<number | null>(null);
  const xs = [...new Set(series.flatMap((s) => s.points.map((p) => p.x)))].sort((a, b) => a - b);
  const ys = series.flatMap((s) => s.points.map((p) => p.y));
  const x = logX ? log2(extent(xs), [M.left, width - M.right], xs) : linear(extent(xs), [M.left, width - M.right]);
  const y = linear([Math.min(0, ...ys), Math.max(...ys)], [HEIGHT - M.bottom, M.top]);

  // Étiquettes de fin seulement si les extrémités sont bien séparées ; sinon la légende suffit.
  const ends = series.map((s) => s.points.reduce((a, b) => (b.x > a.x ? b : a), s.points[0])).filter(Boolean);
  const endYs = ends.map((p) => y(p.y)).sort((a, b) => a - b);
  const endLabels = endYs.every((v, i) => i === 0 || v - endYs[i - 1] >= 14);

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const mx = e.clientX - box.left;
    const nearest = xs.reduce((a, b) => (Math.abs(x(b) - mx) < Math.abs(x(a) - mx) ? b : a), xs[0]);
    setCross(nearest);
    setTip({
      x: x(nearest),
      y: e.clientY - box.top,
      title: `${xLabel} = ${nearest}`,
      rows: series.map((s) => [s.name, formatY(s.points.find((p) => p.x === nearest)?.y ?? NaN)]),
    });
  };

  return (
    <div className="chart" ref={ref}>
      <div className="legend">
        {series.map((s) => (
          <span key={s.name}><i className="line" style={{ background: s.color }} />{s.name}</span>
        ))}
      </div>
      <svg width={width} height={HEIGHT} onMouseMove={onMove} onMouseLeave={() => { setTip(null); setCross(null); }}
        role="img" aria-label={`${yLabel} en fonction de ${xLabel}`}>
        {y.ticks.map((t) => (
          <g key={`y${t}`}>
            <line className="grid" x1={M.left} x2={width - M.right} y1={y(t)} y2={y(t)} />
            <text x={M.left - 8} y={y(t) + 4} textAnchor="end">{formatY(t)}</text>
          </g>
        ))}
        {x.ticks.map((t) => (
          <text key={`x${t}`} x={x(t)} y={HEIGHT - M.bottom + 16} textAnchor="middle">{compact(t)}</text>
        ))}
        <line className="axis" x1={M.left} x2={width - M.right} y1={HEIGHT - M.bottom} y2={HEIGHT - M.bottom} />
        <text x={(M.left + width - M.right) / 2} y={HEIGHT - 6} textAnchor="middle">{xLabel}</text>
        <text transform={`translate(12 ${(M.top + HEIGHT - M.bottom) / 2}) rotate(-90)`} textAnchor="middle">{yLabel}</text>
        {cross !== null && <line className="axis" x1={x(cross)} x2={x(cross)} y1={M.top} y2={HEIGHT - M.bottom} />}

        {series.map((s) => {
          const pts = [...s.points].sort((a, b) => a.x - b.x);
          const last = pts[pts.length - 1];
          return (
            <g key={s.name}>
              <polyline fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round"
                points={pts.map((p) => `${x(p.x)},${y(p.y)}`).join(" ")} />
              {pts.map((p) => (
                <circle key={p.x} cx={x(p.x)} cy={y(p.y)} r={cross === p.x ? 5.5 : 4}
                  fill={s.color} stroke="var(--surface-1)" strokeWidth={2} />
              ))}
              {last && endLabels && <text x={x(last.x) + 10} y={y(last.y) + 4} className="label-strong">{s.name}</text>}
            </g>
          );
        })}
      </svg>
      <Tooltip tip={tip} width={width} />
    </div>
  );
}

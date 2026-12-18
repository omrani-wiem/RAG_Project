import { useState } from "react";
import { Tooltip, useWidth, type TooltipState } from "../components/ui";
import { linear } from "./scale";

export interface BarItem {
  label: string;
  value: number;
  display: string;
  tip?: Array<[string, string]>;
}

const BAR = 14;
const ROW = 30;

/** Barres horizontales à une seule série : valeur au bout, extrémité arrondie de 4 px. */
export function BarList({ items, labelWidth = 130 }: { items: BarItem[]; labelWidth?: number }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [tip, setTip] = useState<TooltipState | null>(null);
  const valueSpace = 70;
  const max = Math.max(...items.map((i) => i.value), 0);
  const x = linear([0, max || 1], [0, Math.max(40, width - labelWidth - valueSpace)], 4, false);
  const height = items.length * ROW;

  return (
    <div className="chart" ref={ref} onMouseLeave={() => setTip(null)}>
      <svg width={width} height={height} role="img" aria-label="Diagramme en barres">
        <line className="axis" x1={labelWidth} x2={labelWidth} y1={0} y2={height} />
        {items.map((item, i) => {
          const y = i * ROW + (ROW - BAR) / 2;
          const w = Math.max(0, x(item.value));
          const r = Math.min(4, w);
          const path =
            w > 0
              ? `M${labelWidth},${y} h${w - r} a${r},${r} 0 0 1 ${r},${r} v${BAR - 2 * r} a${r},${r} 0 0 1 -${r},${r} h-${w - r} z`
              : "";
          return (
            <g
              key={item.label}
              onMouseMove={(e) => {
                const box = (e.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect();
                setTip({ x: e.clientX - box.left, y: e.clientY - box.top, title: item.label,
                  rows: item.tip ?? [["Valeur", item.display]] });
              }}
            >
              <rect x={0} y={i * ROW} width={width} height={ROW} fill="transparent" />
              <text x={labelWidth - 8} y={y + BAR / 2 + 4} textAnchor="end">
                {item.label}
              </text>
              {path && <path d={path} fill="var(--series-1)" />}
              <text x={labelWidth + w + 6} y={y + BAR / 2 + 4} className="label-strong">
                {item.display}
              </text>
            </g>
          );
        })}
      </svg>
      <Tooltip tip={tip} width={width} />
    </div>
  );
}

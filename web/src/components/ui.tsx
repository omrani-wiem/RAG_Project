import { useEffect, useRef, useState, type ReactNode } from "react";

/** Largeur observée d'un conteneur, pour des graphiques SVG responsives. */
export function useWidth<T extends HTMLElement>(fallback = 600) {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(fallback);
  useEffect(() => {
    if (!ref.current) return;
    const obs = new ResizeObserver(([entry]) => setWidth(Math.max(240, entry.contentRect.width)));
    obs.observe(ref.current);
    return () => obs.disconnect();
  }, []);
  return [ref, width] as const;
}

export function StatTile({ label, value, hint }: { label: string; value: ReactNode; hint?: ReactNode }) {
  return (
    <div className="tile">
      <div className="label">{label}</div>
      <div className="value">{value}</div>
      {hint && <div className="hint">{hint}</div>}
    </div>
  );
}

/** Carte de graphique avec bascule vers la vue tableau (accessibilité). */
export function ChartCard({
  title,
  subtitle,
  table,
  actions,
  children,
}: {
  title: string;
  subtitle?: string;
  table?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
}) {
  const [showTable, setShowTable] = useState(false);
  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2>{title}</h2>
          {subtitle && <p className="sub">{subtitle}</p>}
        </div>
        <div className="row">
          {actions}
          {table && (
            <button className="btn small" onClick={() => setShowTable((v) => !v)}>
              {showTable ? "Graphique" : "Tableau"}
            </button>
          )}
        </div>
      </div>
      {showTable ? <div className="table-wrap">{table}</div> : children}
    </section>
  );
}

export interface TooltipState {
  x: number;
  y: number;
  title: string;
  rows: Array<[string, string]>;
}

export function Tooltip({ tip, width }: { tip: TooltipState | null; width: number }) {
  if (!tip) return null;
  const left = tip.x > width - 180 ? tip.x - 170 : tip.x + 14;
  return (
    <div className="tooltip" style={{ left, top: Math.max(0, tip.y - 10) }}>
      <div className="t-title">{tip.title}</div>
      {tip.rows.map(([k, v]) => (
        <div className="t-row" key={k}>
          <span>{k}</span>
          <b>{v}</b>
        </div>
      ))}
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="empty">{children}</div>;
}

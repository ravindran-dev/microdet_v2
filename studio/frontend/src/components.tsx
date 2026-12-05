import { type ReactNode, useEffect, useId, useRef } from "react";
import { Icon } from "./icons.tsx";
import type { Table } from "./lib/types.ts";

export const PageHeader = ({ title, about, children }: { title: string; about?: string; children?: ReactNode }) => (
  <div className="page-head">
    <div><h1>{title}</h1>{about && <p className="about">{about}</p>}</div>
    {children}
  </div>
);

export const Panel = ({ title, children, actions }: { title: string; children: ReactNode; actions?: ReactNode }) => (
  <section className="panel">
    <div className="panel-head"><h2>{title}</h2>{actions}</div>
    {children}
  </section>
);

export const Empty = ({ children, icon }: { children: ReactNode; icon?: string }) => (
  <div className="empty">{icon && <Icon name={icon} size={22} />}<div>{children}</div></div>
);
export const ErrorPanel = ({ message, retry }: { message: string; retry?: () => void }) => (
  <div className="error-panel" role="alert">✘ {message} {retry && <button type="button" onClick={retry}>Retry</button>}</div>
);

const ICONS: Record<string, string> = {
  queued: "…", running: "▶", cancelling: "…", cancelled: "■", succeeded: "✔", failed: "✘", interrupted: "!",
};
export const Badge = ({ status }: { status: string }) => (
  <span className={`badge ${status}`}>{ICONS[status] ?? "·"} {status === "succeeded" ? "completed" : status}</span>
);

export const Metric = ({ label, value }: { label: string; value: ReactNode }) => (
  <div className="metric"><span>{label}</span><strong>{value ?? "unavailable"}</strong></div>
);

export function Field({ label, children, hint, className = "" }: { label: string; children: (id: string) => ReactNode; hint?: string; className?: string }) {
  const id = useId();
  return <div className={`field ${className}`}><label htmlFor={id}>{label}</label>{children(id)}{hint && <small>{hint}</small>}</div>;
}

export function Slider({ label, value, min, max, step, onChange }: {
  label: string; value: number; min: number; max: number; step: number; onChange: (v: number) => void;
}) {
  const id = useId();
  return (
    <div className="field">
      <label htmlFor={id} className="slider-label"><span>{label}: </span><span className="mono">{value.toFixed(2)}</span></label>
      <input id={id} type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
    </div>
  );
}

export const DataTable = ({ table }: { table: Table }) => (
  <div className="table-block">
    <h3>{table.title}</h3>
    <div className="table-scroll" tabIndex={0} role="region" aria-label={table.title}>
      <table>
        <thead><tr>{table.columns.map((c) => <th key={c} scope="col">{c}</th>)}</tr></thead>
        <tbody>{table.rows.map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j}>{c}</td>)}</tr>)}</tbody>
      </table>
    </div>
  </div>
);

export function Copyable({ label, text }: { label: string; text: string }) {
  return (
    <div className="copyable">
      <div className="panel-head"><h3>{label}</h3>
        <button type="button" onClick={() => navigator.clipboard.writeText(text)}><Icon name="copy" size={15} />Copy</button></div>
      <pre>{text}</pre>
    </div>
  );
}

export function Dialog({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => { ref.current?.showModal(); }, []);
  return (
    <dialog ref={ref} onClose={onClose} aria-label={title}>
      <div className="panel-head"><h2>{title}</h2><button type="button" onClick={onClose}>Close</button></div>
      {children}
    </dialog>
  );
}

/** Restrained line chart with labelled axes; always paired with a table alternative. */
export function LineChart({ title, x, y, points }: { title: string; x: string; y: string; points: [number, number][] }) {
  if (points.length < 2) return <Empty>{title}: not enough measured points yet.</Empty>;
  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const px = (v: number) => 56 + ((v - x0) / (x1 - x0 || 1)) * 524;
  const py = (v: number) => 170 - ((v - y0) / (y1 - y0 || 1)) * 150;
  return (
    <figure className="chart">
      <figcaption>{title}</figcaption>
      <svg viewBox="0 0 600 210" role="img" aria-label={`${title}: ${y} by ${x}`}>
        <path className="axis" d="M56 16V170H584" />
        <polyline points={points.map((p) => `${px(p[0])},${py(p[1])}`).join(" ")} />
        <text x="50" y="24" textAnchor="end">{y1.toFixed(3)}</text>
        <text x="50" y="170" textAnchor="end">{y0.toFixed(3)}</text>
        <text x="56" y="188">{x0}</text><text x="584" y="188" textAnchor="end">{x1}</text>
        <text x="320" y="204" textAnchor="middle">{x}</text>
        <text x="12" y="100" transform="rotate(-90 12 100)" textAnchor="middle">{y}</text>
      </svg>
    </figure>
  );
}

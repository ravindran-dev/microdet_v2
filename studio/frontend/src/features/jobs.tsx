import { type FormEvent, useCallback, useEffect, useState } from "react";
import { Badge, Copyable, DataTable, Empty, ErrorPanel, Field, LineChart, PageHeader, Panel } from "../components.tsx";
import { api, downloadFrom, save } from "../lib/api.ts";
import { parseEpochs, toCsv } from "../lib/export.ts";
import type { Job, Tool } from "../lib/types.ts";
import { useStudio } from "../state.ts";

const FINISHED = ["succeeded", "failed", "cancelled", "interrupted"];
let toolCache: Promise<Tool[]> | null = null;
const loadTools = () => (toolCache ??= api.tools().catch((e) => { toolCache = null; throw e; }));

/** Form generated from the shared tool definition, with live progress, cancel and results. */
export function JobRunner({ type, prefill = {}, onDone }: { type: string; prefill?: Record<string, string>; onDone?: (j: Job) => void }) {
  const { overview } = useStudio();
  const [tool, setTool] = useState<Tool | null>(null);
  const [values, setValues] = useState<Record<string, string>>({});
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState("");

  useEffect(() => { if (overview?.tools) loadTools().then((t) => setTool(t.find((x) => x.type === type) ?? null)).catch((e) => setError(e.message)); }, [type, overview]);
  // Reattach to this tool's newest job after a reload.
  useEffect(() => { if (overview?.tools) api.jobs().then((all) => { const j = all.find((x) => x.type === type); if (j) api.job(j.id).then(setJob); }).catch(() => {}); }, [type, overview]);
  const running = job != null && !FINISHED.includes(job.status);
  useEffect(() => {
    if (!job || !running) return;
    const timer = setTimeout(async () => {
      try {
        const next = await api.job(job.id);
        setJob(next);
        if (FINISHED.includes(next.status)) onDone?.(next);
      } catch (e) { setError((e as Error).message); setJob({ ...job }); }
    }, 800);
    return () => clearTimeout(timer);
  }, [job, running]);

  if (overview && !overview.tools) return <Empty>Tools that read or write files are disabled for remote access. Use the CLI on the server.</Empty>;
  if (!tool) return error ? <ErrorPanel message={error} /> : <div className="skeleton" aria-label="Loading" />;
  const value = (k: string, d: string) => values[k] ?? (prefill[k] || d);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setError("");
    try {
      const body = Object.fromEntries(tool!.fields.map((f) => [f.key, value(f.key, f.default)]));
      setJob(await api.startJob(type, body));
    } catch (err) { setError((err as Error).message); }
  }

  const epochs = parseEpochs(job?.log ?? []);
  return (
    <div className="job">
      <form onSubmit={submit}>
        <p className="muted">{tool.about} Paths are relative to the Studio workspace folder.</p>
        <div className="form-grid">
          {tool.fields.map((f) => (
            <Field key={f.key} label={f.label + (f.required ? " *" : "")} hint={f.hint}>
              {(id) => f.choices.length
                ? <select id={id} value={value(f.key, f.default)} onChange={(e) => setValues({ ...values, [f.key]: e.target.value })}>{f.choices.map((c) => <option key={c}>{c}</option>)}</select>
                : <input id={id} required={f.required} inputMode={f.kind === "int" || f.kind === "float" ? "decimal" : undefined} value={value(f.key, f.default)} onChange={(e) => setValues({ ...values, [f.key]: e.target.value })} />}
            </Field>
          ))}
        </div>
        <div className="bar">
          <button className="primary" disabled={running}>Start</button>
          <button type="button" disabled={!running || job?.status === "cancelling"} onClick={() => job && api.cancelJob(job.id).then((j) => setJob({ ...job, ...j })).catch((e) => setError(e.message))}>Cancel</button>
          <button type="button" disabled={running} onClick={() => confirm("Reset this form to its defaults?") && setValues({})}>Reset</button>
        </div>
      </form>
      {error && <ErrorPanel message={error} />}
      {!job ? <Empty>No job has been started here.</Empty> : (
        <div aria-live="polite">
          <p><Badge status={job.status} /> {job.seconds != null && <span className="muted">after {job.seconds.toFixed(1)} s</span>}</p>
          {running && <progress aria-label="Job running" />}
          {job.error && job.status !== "cancelled" && <ErrorPanel message={job.error} />}
          {epochs.length > 0 && (
            <>
              <div className="cards">
                <LineChart title="Training loss" x="epoch" y="loss" points={epochs.map((p) => [p.epoch, p.loss])} />
                <LineChart title="Validation AP (val split)" x="epoch" y="mAP50-95" points={epochs.flatMap((p) => (p.map == null ? [] : [[p.epoch, p.map] as [number, number]]))} />
              </div>
              <button type="button" onClick={() => save("training.csv", new Blob([toCsv([["epoch", "loss", "val_mAP50_95"], ...epochs.map((p) => [p.epoch, p.loss, p.map ?? "unavailable"])])], { type: "text/csv" }))}>Export metrics CSV</button>
            </>
          )}
          {job.tables?.map((t) => <DataTable key={t.title} table={t} />)}
          {job.artifacts.length > 0 && <div className="bar">{job.artifacts.map((a) => <button key={a} type="button" onClick={() => downloadFrom(`/api/v1/jobs/${job.id}/files/${encodeURIComponent(a)}`, a).catch((e) => setError(e.message))}>Download {a}</button>)}</div>}
          {job.log && job.log.length > 0 && <details open={running}><summary>Log (last {job.log.length} lines)</summary><pre className="log">{job.log.join("\n")}</pre></details>}
          <Copyable label="CLI equivalent (as run)" text={job.command} />
        </div>
      )}
    </div>
  );
}

const useModelFile = () => ({ model: useStudio().model?.file ?? "" });

export const Train = () => (
  <>
    <PageHeader title="Train" about="Train a model on a local COCO dataset." />
    <Panel title="Training job">
      <p className="muted">Cancelling stops the process. Resume with <code>&lt;run&gt;/weights/last.ckpt</code>, which holds the last finished epoch.</p>
      <JobRunner type="train" />
    </Panel>
  </>
);
export const Validate = () => (
  <>
    <PageHeader title="Validate" about="Measure accuracy on held-out data." />
    <Panel title="Validation job">
      <p className="muted">COCO AP summarises all confidence levels; precision, recall and F1 describe one threshold only.</p>
      <JobRunner type="validate" prefill={useModelFile()} />
    </Panel>
  </>
);
export const ExportPage = () => (
  <>
    <PageHeader title="Export" about="Convert a model to ONNX and check it against PyTorch." />
    <Panel title="Export to ONNX">
      <p className="muted">ONNX with a fixed input size. FP32 is kept only if it matches PyTorch. FP16 and INT8 are derived from it and rejected if validation mAP50-95 drops by more than the limit; INT8 needs a dataset file for calibration (train split) and the check (val split). On CPU, ONNX Runtime ran neither faster than FP32 here: they mainly save size. Other formats are not implemented.</p>
      <JobRunner type="export" prefill={useModelFile()} />
    </Panel>
  </>
);

interface Run { id: string; result: any }
const comparable = (a: any, b: any) => a.device === b.device && a.precision === b.precision && String(a.input_shape) === String(b.input_shape);

export function Benchmarks() {
  const { path, overview } = useStudio();
  const [runs, setRuns] = useState<Run[]>([]);
  const collect = useCallback(async () => {
    const done = (await api.jobs()).filter((j) => j.type === "benchmark" && j.status === "succeeded");
    const full = await Promise.all(done.map((j) => api.job(j.id)));
    setRuns(full.map((j) => ({ id: j.id, result: j.result })));
  }, []);
  useEffect(() => { if (path === "/benchmarks" && overview?.tools) collect().catch(() => {}); }, [path, overview, collect]);
  const rows = runs.map(({ id, result: r }) => [id, r.backend, r.device, r.precision, r.input_shape.join("×"), r.runs,
    r.latency_ms.end_to_end.p50, r.latency_ms.end_to_end.p95, r.latency_ms.forward.p50, r.throughput_images_per_s,
    r.parameters ?? "unavailable", r.file_bytes ?? "unavailable", r.peak_vram_mb ?? "unavailable",
    runs.length > 1 && !comparable(runs[0].result, r) ? "no" : "yes"]);
  const columns = ["run", "backend", "device", "precision", "input", "runs", "e2e p50 ms", "e2e p95 ms", "forward p50 ms", "images/s", "params", "file bytes", "peak VRAM MB", "comparable with newest"];
  return (
    <>
      <PageHeader title="Benchmarks" about="Measure latency on this machine." />
      <Panel title="Run a benchmark"><JobRunner type="benchmark" prefill={useModelFile()} onDone={() => collect().catch(() => {})} /></Panel>
      <Panel title="Measured runs" actions={<button type="button" disabled={!rows.length} onClick={() => save("benchmarks.csv", new Blob([toCsv([columns, ...rows])], { type: "text/csv" }))}>Export CSV</button>}>
        {rows.length === 0 ? <Empty>No completed benchmark in this server session.</Empty> : (
          <>
            <DataTable table={{ title: "Comparison", columns, rows: rows.map((r) => r.map(String)) }} />
            <p className="muted">Only rows with matching device, precision and input shape are like-for-like. Timing uses a synthetic 1280×720 input.</p>
          </>
        )}
      </Panel>
    </>
  );
}

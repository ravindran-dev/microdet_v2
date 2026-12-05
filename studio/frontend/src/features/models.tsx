import { useState } from "react";
import { Dialog, Empty, ErrorPanel, Field, Panel } from "../components.tsx";
import { api } from "../lib/api.ts";
import type { Model } from "../lib/types.ts";
import { useStudio } from "../state.ts";
import { JobRunner } from "./jobs.tsx";

export function Models() {
  const { models, overview, refresh, setModelId, navigate } = useStudio();
  const [query, setQuery] = useState("");
  const [path, setPath] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [remove, setRemove] = useState<Model | null>(null);
  const match = (text: string) => text.toLowerCase().includes(query.toLowerCase());
  const loaded = models.filter((m) => match(`${m.id} ${m.architecture} ${m.backend} ${m.names.join(" ")}`));

  async function load() {
    setBusy(true); setError("");
    try { const m = await api.loadModel(path); await refresh(); setModelId(m.id); setPath(""); }
    catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  }

  return (
    <>
      <Field label="Search by name, class or runtime">{(id) => <input id={id} type="search" value={query} onChange={(e) => setQuery(e.target.value)} />}</Field>
      {overview?.tools && (
        <Panel title="Load local weights">
          <form className="bar" onSubmit={(e) => { e.preventDefault(); load(); }}>
            <input aria-label="Model file inside the workspace" placeholder="runs/…/weights/best.pt" value={path} onChange={(e) => setPath(e.target.value)} required />
            <button className="primary" disabled={busy}>{busy ? "Loading…" : "Load"}</button>
          </form>
          {error && <ErrorPanel message={error} />}
        </Panel>
      )}
      <Panel title="Loaded models">
        {loaded.length === 0 ? <Empty>{models.length ? "No match." : "No model is loaded. Load a .pt, .ckpt or .onnx file."}</Empty> : (
          <div className="cards">{loaded.map((m) => (
            <article key={m.id} className="card">
              <h3>{m.id}</h3>
              <dl>
                <dt>Architecture</dt><dd>{m.architecture}</dd>
                <dt>Classes ({m.names.length})</dt><dd>{m.names.join(", ")}</dd>
                <dt>Parameters</dt><dd>{m.parameters?.toLocaleString() ?? "unavailable"}</dd>
                <dt>File</dt><dd>{m.file} · {(m.file_bytes / 1e6).toFixed(2)} MB</dd>
                <dt>SHA-256</dt><dd className="mono">{m.sha256}</dd>
                <dt>Input</dt><dd>{m.input_shape.join("×")}</dd>
                <dt>Licence / model card</dt><dd>not recorded in the file</dd>
              </dl>
              {m.warnings.map((w) => <p key={w} className="warning">! {w}</p>)}
              <div className="bar">
                <button type="button" onClick={() => { setModelId(m.id); navigate("/detect"); }}>Use for detection</button>
                {overview?.tools && <button type="button" onClick={() => setRemove(m)}>Unload</button>}
              </div>
            </article>
          ))}</div>
        )}
      </Panel>
      <Panel title="Registry">
        <div className="table-scroll"><table>
          <thead><tr><th scope="col">Model</th><th scope="col">Weights published</th><th scope="col">Installed</th></tr></thead>
          <tbody>{overview?.registry.filter((m) => match(m.id)).map((m) => <tr key={m.id}><td>{m.id}</td><td>{m.published ? "yes" : "no: train it yourself"}</td><td>{m.installed ? "yes" : "no"}</td></tr>)}</tbody>
        </table></div>
        {overview?.tools && <details><summary>Download, verify or remove a cached registry model</summary><JobRunner type="models" onDone={refresh} /></details>}
      </Panel>
      {remove && (
        <Dialog title="Unload model" onClose={() => setRemove(null)}>
          <p>Unload <strong>{remove.id}</strong> from this server? The file on disk is not deleted.</p>
          <button type="button" className="primary" onClick={() => api.unloadModel(remove.id).then(refresh).catch((e) => setError(e.message)).finally(() => setRemove(null))}>Unload</button>
        </Dialog>
      )}
    </>
  );
}

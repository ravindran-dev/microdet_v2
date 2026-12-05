import { useEffect, useMemo, useRef, useState } from "react";
import { Copyable, Empty, ErrorPanel, Field, Metric, Slider } from "../components.tsx";
import { save } from "../lib/api.ts";
import { useBrowserRuntime } from "../lib/browser.ts";
import { detect } from "../lib/runtime.ts";
import { RuntimePicker } from "./runtime.tsx";
import { area, detectionRows, filterDetections, quote, toCsv } from "../lib/export.ts";
import type { Prediction } from "../lib/types.ts";
import { Icon } from "../icons.tsx";
import { useStudio } from "../state.ts";
import { classColor, drawDetections, ImageCanvas, type Mode } from "./canvas.tsx";

export const RUN_FLOOR = 0.05; // run once at a low threshold; the slider then filters without re-running
const MAX_BYTES = 15 * 1024 * 1024;
type Sort = "score" | "class" | "area";

export function ImageDetect() {
  const { model: serverModel, runtime } = useStudio();
  const browser = useBrowserRuntime();
  const b = browser.status === "ready" ? browser.model : null;
  // The model that will run, whichever runtime holds it.
  const model = runtime === "browser"
    ? b && { id: b.id, file: b.file, names: b.names, fixed_input: true, input_shape: b.inputShape, warnings: [] as string[] }
    : serverModel;
  const [file, setFile] = useState<File | null>(null);
  const [bitmap, setBitmap] = useState<ImageBitmap | null>(null);
  const [result, setResult] = useState<Prediction | null>(null);
  const [state, setState] = useState<"idle" | "running" | "cancelled" | "complete">("idle");
  const [error, setError] = useState("");
  const [conf, setConf] = useState(0.25);
  const [iou, setIou] = useState(0.45);
  const [maxDet, setMaxDet] = useState("300");
  const [imgsz, setImgsz] = useState("");
  const [agnostic, setAgnostic] = useState(false);
  const [hidden, setHidden] = useState<Set<number>>(new Set());
  const [mode, setMode] = useState<Mode>("annotated");
  const [split, setSplit] = useState(0.5);
  const [boxes, setBoxes] = useState(true);
  const [labels, setLabels] = useState(true);
  const [opacity, setOpacity] = useState(1);
  const [selected, setSelected] = useState(-1);
  const [sort, setSort] = useState<Sort>("score");
  const abort = useRef<AbortController | null>(null);

  const stale = () => { setResult(null); setState("idle"); setSelected(-1); };
  useEffect(() => { stale(); setHidden(new Set()); setImgsz(""); }, [model?.id, runtime]);

  async function open(next: File | undefined) {
    if (!next) return;
    setError("");
    if (next.size > MAX_BYTES) return setError("The image is larger than 15 MB.");
    try {
      const decoded = await createImageBitmap(next);
      abort.current?.abort();
      setBitmap(decoded);
      setFile(next);
      stale();
    } catch {
      setError(`${next.name} could not be decoded as an image.`);
    }
  }

  async function run() {
    if (!file || !model) return;
    abort.current = new AbortController();
    setState("running");
    setError("");
    try {
      const body = await detect(runtime, model.id, file, file.name, {
        conf: RUN_FLOOR, iou, maxDet: Number(maxDet) || 300, imgsz, agnostic,
      }, abort.current.signal);
      setResult(body);
      setSelected(-1);
      setState("complete");
    } catch (e) {
      if ((e as Error).name === "AbortError") return setState("cancelled");
      setState("idle");
      setError((e as Error).message);
    }
  }

  const detections = useMemo(() => {
    const list = filterDetections(result?.detections ?? [], conf, hidden);
    const key = { score: (a: any, b: any) => b.score - a.score, area: (a: any, b: any) => area(b) - area(a),
      class: (a: any, b: any) => a.class_name.localeCompare(b.class_name) || b.score - a.score }[sort];
    return [...list].sort(key);
  }, [result, conf, hidden, sort]);
  useEffect(() => setSelected(-1), [conf, hidden, sort]);
  const style = useMemo(() => ({ boxes, labels, opacity, selected }), [boxes, labels, opacity, selected]);
  const counts = detections.reduce<Record<string, number>>((m, d) => ({ ...m, [d.class_name]: (m[d.class_name] ?? 0) + 1 }), {});
  const exported = () => ({ ...result, confidence_filter: conf, hidden_class_ids: [...hidden], units: "original image pixels", detections });
  const stem = file?.name.replace(/\.[^.]+$/, "") ?? "image";

  function saveAnnotated() {
    if (!bitmap) return;
    const canvas = document.createElement("canvas");
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const ctx = canvas.getContext("2d")!;
    ctx.drawImage(bitmap, 0, 0);
    drawDetections(ctx, detections, bitmap.width, bitmap.height, Math.max(1, bitmap.width / 900), { ...style, selected: -1 });
    canvas.toBlob((b) => b && save(`${stem}-annotated.png`, b));
  }

  const command = `microdet predict --model ${quote(model?.file ?? "model.pt")} --source ${quote(file?.name ?? "image.jpg")} --conf ${conf.toFixed(2)} --iou ${iou.toFixed(2)}`;
  const python = `from microdet import MicroDet\n\nmodel = MicroDet(${JSON.stringify(model?.file ?? "model.pt")})\nresults = model.predict(${JSON.stringify(file?.name ?? "image.jpg")}, conf=${conf.toFixed(2)}, iou=${iou.toFixed(2)})\nresults[0].save("output.jpg")`;

  return (
    <div className="workspace detect">
      <div className="viewer-column">
        <section className="viewer-panel" aria-label="Image viewer">
          <div className="toolbar">
            <label className="button"><Icon name="open" />Open file
              <input id="image-input" className="sr" type="file" accept="image/jpeg,image/png,image/webp,image/bmp" onChange={(e) => { open(e.target.files?.[0]); e.target.value = ""; }} />
            </label>
            <span className="mono muted filename">{file && bitmap ? `${file.name} (${bitmap.width}×${bitmap.height})` : "No file selected"}</span>
            <span className="spacer" />
            {file && <button type="button" onClick={() => { abort.current?.abort(); setFile(null); setBitmap(null); stale(); }}>Clear</button>}
            {state === "running"
              ? <button type="button" onClick={() => abort.current?.abort()}>Cancel</button>
              : <button type="button" className="primary" disabled={!file || !model} onClick={run}><Icon name="play" />{state === "cancelled" ? "Retry" : "Run detection"}</button>}
          </div>
          <div className="drop" onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); open(e.dataTransfer.files[0]); }}>
            {bitmap ? (
              <ImageCanvas bitmap={bitmap} detections={detections} mode={result ? mode : "original"} split={split} style={style} onSelect={setSelected}>
                <span className="divider" />
                <div className="segmented" role="tablist" aria-label="View">
                  {(["original", "annotated", "compare"] as Mode[]).map((m) => <button key={m} type="button" role="tab" aria-selected={mode === m} disabled={!result} onClick={() => setMode(m)}>{m[0].toUpperCase() + m.slice(1)}</button>)}
                </div>
                <label><input type="checkbox" checked={boxes} onChange={(e) => setBoxes(e.target.checked)} /> Boxes</label>
                <label><input type="checkbox" checked={labels} onChange={(e) => setLabels(e.target.checked)} /> Labels</label>
                <label>Opacity <input type="range" min="0.2" max="1" step="0.05" value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} /></label>
                {mode === "compare" && result && <label>Divider <input type="range" min="0" max="1" step="0.01" value={split} onChange={(e) => setSplit(Number(e.target.value))} /></label>}
              </ImageCanvas>
            ) : (
              <Empty icon="image"><p>Drop an image here, or use Open file.</p><small>{runtime === "browser" ? "It stays in this browser and is not uploaded." : "It is processed by this server and not saved."}</small></Empty>
            )}
          </div>
        </section>
        {error && <ErrorPanel message={error} retry={file && model ? run : undefined} />}
        <div className="bar actions">
          <button type="button" disabled={!result} onClick={saveAnnotated}><Icon name="download" />Save annotated</button>
          <button type="button" disabled={!result} onClick={() => save(`${stem}.json`, new Blob([JSON.stringify(exported(), null, 2)], { type: "application/json" }))}>JSON</button>
          <button type="button" disabled={!result} onClick={() => save(`${stem}.csv`, new Blob([toCsv(detectionRows(detections))], { type: "text/csv" }))}>CSV</button>
          <button type="button" disabled={!result} onClick={() => navigator.clipboard.writeText(`${file?.name}: ${detections.length} detections at confidence ≥ ${conf.toFixed(2)} (${Object.entries(counts).map(([k, v]) => `${k} ${v}`).join(", ") || "none"}); model ${result?.model_id}`)}><Icon name="copy" />Copy summary</button>
          <span className="spacer" />
          <p role="status" aria-live="polite" className="muted">
            {{ idle: file ? "Ready." : "", running: "Running detection…", cancelled: "Cancelled. Source and settings are kept.", complete: "Detection complete." }[state]}
          </p>
        </div>
      </div>
      <aside className="panel inspector" aria-label="Model, settings and results">
        <h2>Settings</h2>
        <RuntimePicker />
        {model?.warnings.map((w) => <p key={w} className="warning">! {w}</p>)}
        <Slider label="Confidence" min={RUN_FLOOR} max={0.95} step={0.01} value={conf} onChange={setConf} />
        <Slider label="NMS IoU" min={0.1} max={0.9} step={0.01} value={iou} onChange={(v) => { setIou(v); stale(); }} />
        {model && model.names.length > 1 && (
          <fieldset><legend>Classes</legend>
            {model.names.map((n, i) => <label key={n}><input type="checkbox" checked={!hidden.has(i)} onChange={() => setHidden((h) => { const next = new Set(h); next.has(i) ? next.delete(i) : next.add(i); return next; })} /> {n}</label>)}
          </fieldset>
        )}
        <details><summary>Advanced options</summary>
          <Field label="Input size" hint={model?.fixed_input ? "Fixed by the exported model." : `Blank uses ${model?.input_shape.join("×") ?? "the model default"}. Multiple of 32.`}>
            {(id) => <input id={id} type="number" step={32} min={32} max={2048} value={imgsz} disabled={model?.fixed_input} onChange={(e) => { setImgsz(e.target.value); stale(); }} />}
          </Field>
          <Field label="Max detections">{(id) => <input id={id} type="number" min={1} max={1000} value={maxDet} onChange={(e) => { setMaxDet(e.target.value); stale(); }} />}</Field>
          <label><input type="checkbox" checked={agnostic} onChange={(e) => { setAgnostic(e.target.checked); stale(); }} /> Class-agnostic NMS</label>
          <p className="muted">Backend, device and precision are fixed when the model is loaded.</p>
        </details>
        <h2>Results</h2>
        {!result ? <p className="muted">Nothing has been run for these settings.</p> : (
          <>
            <div className="metrics pair">
              <Metric label="Detections" value={detections.length} />
              <Metric label="Forward" value={`${result.timing_ms.forward.toFixed(2)} ms`} />
              <Metric label="Postprocess" value={`${result.timing_ms.postprocess.toFixed(2)} ms`} />
              <Metric label="Runtime" value={`${result.backend} ${result.device}`} />
            </div>
            {detections.length === 0 && <Empty>No detections at this threshold. This does not prove the image contains no objects; the model only knows: {model?.names.join(", ")}.</Empty>}
            <Field className="sort" label="Sort by">{(id) => <select id={id} value={sort} onChange={(e) => setSort(e.target.value as Sort)}><option value="score">confidence</option><option value="class">class</option><option value="area">box area</option></select>}</Field>
            <p className="muted">{Object.entries(counts).map(([k, v]) => `${k}: ${v}`).join(" · ")}</p>
            <div className="table-scroll" tabIndex={0} role="region" aria-label="Detections">
              <table>
                <thead><tr><th scope="col">Class</th><th scope="col">Score</th><th scope="col">Box (px)</th></tr></thead>
                <tbody>{detections.map((d, i) => (
                  <tr key={i} tabIndex={0} aria-selected={i === selected} onClick={() => setSelected(i)}
                    onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setSelected(i); } }}
                    ref={(el) => { if (el && i === selected) el.scrollIntoView({ block: "nearest" }); }}>
                    <td><span className="swatch" style={{ background: classColor(d.class_id) }} />{d.class_name}</td>
                    <td>{d.score.toFixed(3)}</td><td>{d.xyxy_original_pixels.map(Math.round).join(", ")}</td>
                  </tr>))}</tbody>
              </table>
            </div>
          </>
        )}
        <details><summary>CLI and Python equivalents</summary><Copyable label="CLI" text={command} /><Copyable label="Python" text={python} /></details>
      </aside>
    </div>
  );
}

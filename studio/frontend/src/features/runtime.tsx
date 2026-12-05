import { useEffect } from "react";
import { forget, loadFiles, restore, useBrowserRuntime, webgpuAvailable } from "../lib/browser.ts";
import { useStudio } from "../state.ts";
import { Icon } from "../icons.tsx";

const mb = (n: number) => `${(n / 1024 / 1024).toFixed(1)} MB`;

/** Choose where detection runs, and load the browser model when it runs here. */
export function RuntimePicker() {
  const { runtime, setRuntime, models, navigate } = useStudio();
  const b = useBrowserRuntime();
  useEffect(() => { if (runtime === "browser") restore(); }, [runtime]);
  return (
    <div className="runtime-picker">
      <div className="segmented full" role="group" aria-label="Run detection on">
        <button type="button" aria-pressed={runtime === "server"} onClick={() => setRuntime("server")}>This server</button>
        <button type="button" aria-pressed={runtime === "browser"} onClick={() => setRuntime("browser")}>This browser</button>
      </div>
      {runtime === "server" ? (
        models.length === 0
          ? <p className="muted">No model is loaded on the server. <button type="button" className="link" onClick={() => navigate("/models")}>Load a local model</button></p>
          : <p className="muted">Images are sent to this MicroDet server and not saved.</p>
      ) : (
        <div className="browser-model">
          <p className="muted">Runs an exported ONNX model with ONNX Runtime Web ({webgpuAvailable() ? "WebGPU, with WebAssembly as fallback" : "WebAssembly; this browser has no WebGPU"}). Images are not uploaded.</p>
          {b.status === "ready" && b.model && (
            <dl className="facts compact">
              <dt>Model</dt><dd className="mono">{b.model.file}</dd>
              <dt>Runtime</dt><dd className="mono">onnxruntime-web · {b.model.device} · {b.model.precision}</dd>
              <dt>Classes</dt><dd>{b.model.names.join(", ")}</dd>
              <dt>Input</dt><dd className="mono">{b.model.inputShape.join("×")}</dd>
              <dt>Start-up</dt><dd className="mono">{b.model.initMs.toFixed(0)} ms + warm-up {b.model.warmupMs.toFixed(0)} ms</dd>
              <dt>Checksum</dt><dd>{b.model.checksum === "verified" ? "matches manifest" : "not checked (no manifest)"} · {mb(b.model.bytes)}</dd>
            </dl>
          )}
          {b.model?.fallback.length ? <p className="warning">! WebGPU was not used: {b.model.fallback.join("; ")}</p> : null}
          {b.status === "loading" && <p role="status">Initialising the model in this browser…</p>}
          {b.status === "error" && <p className="error-text" role="alert">{b.error}</p>}
          <div className="bar">
            <label className="button"><Icon name="open" />{b.model ? "Change model" : "Choose ONNX model"}
              <input id="browser-model-input" className="sr" type="file" multiple accept=".onnx,.json,application/json"
                onChange={(e) => { loadFiles([...(e.target.files ?? [])]); e.target.value = ""; }} />
            </label>
            {b.cached && <button type="button" onClick={forget}>Forget cached model</button>}
          </div>
          <small className="muted">Select the .onnx file from <span className="mono">microdet export</span>; add its .json manifest to verify the checksum.</small>
        </div>
      )}
    </div>
  );
}

/** The model detection will use, from whichever runtime is selected. */
export function useActiveModel() {
  const { runtime, model } = useStudio();
  const b = useBrowserRuntime();
  if (runtime === "browser") {
    return b.status === "ready" && b.model
      ? { id: b.model.id, file: b.model.file, label: `onnxruntime-web ${b.model.device}`, where: "this browser" }
      : null;
  }
  return model ? { id: model.id, file: model.file, label: `${model.backend} ${model.device}`, where: "this MicroDet server" } : null;
}

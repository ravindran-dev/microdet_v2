import type { Theme } from "../app.tsx";
import { Copyable, Field, Metric, PageHeader, Panel } from "../components.tsx";
import { save } from "../lib/api.ts";
import { useStudio } from "../state.ts";
import { forget, useBrowserRuntime, webgpuAvailable } from "../lib/browser.ts";

export function Settings() {
  const { theme, setTheme, overview, models, runtime } = useStudio();
  const browser = useBrowserRuntime();
  // Deliberately excludes paths, file names, tokens and media.
  const diagnostics = () => ({
    ...overview, registry: overview?.registry.map((m) => ({ id: m.id, installed: m.installed })),
    models: models.map((m) => ({ architecture: m.architecture, backend: m.backend, device: m.device, precision: m.precision, classes: m.names.length })),
    browser: navigator.userAgent,
    browser_runtime: { selected: runtime === "browser", webgpu: webgpuAvailable(), status: browser.status, device: browser.model?.device, precision: browser.model?.precision },
  });
  return (
    <>
      <PageHeader title="Settings" about="Appearance, runtime and privacy." />
      <Panel title="Appearance">
        <Field label="Theme" hint="Reduced motion follows your system setting.">{(id) => <select id={id} value={theme} onChange={(e) => setTheme(e.target.value as Theme)}><option>system</option><option>light</option><option>dark</option></select>}</Field>
        <button type="button" onClick={() => { localStorage.clear(); setTheme("system"); }}>Clear saved preferences</button>
      </Panel>
      <Panel title="Runtime">
        <div className="metrics">
          <Metric label="Mode" value={overview?.mode} />
          <Metric label="GPU" value={overview?.gpu} />
          <Metric label="Detection runs on" value={runtime === "browser" ? "this browser" : "this server"} />
          <Metric label="Browser runtime" value={browser.status === "ready" && browser.model ? `onnxruntime-web · ${browser.model.device} · ${browser.model.precision}` : webgpuAvailable() ? "WebGPU available; no model loaded" : "WebAssembly only; no model loaded"} />
        </div>
        <p className="muted">The device is chosen when the server starts: <code>microdet studio --model best.pt --device cpu</code>. The model cache and output folders are managed on the server.</p>
        {browser.cached && <button type="button" onClick={forget}>Forget the browser model</button>}
        <button type="button" onClick={() => save("microdet-diagnostics.json", new Blob([JSON.stringify(diagnostics(), null, 2)], { type: "application/json" }))}>Export redacted diagnostics</button>
      </Panel>
      <Panel title="Privacy">
        <p>Uploads for image, video preview and camera detection are decoded in memory and not saved. With "This browser" selected, images and camera frames are processed on this device and never uploaded. Stored in this browser: theme and runtime preferences, a session API token if used, and the browser model file you chose (until you forget it). No media is stored. Jobs you start write files inside the workspace folder.</p>
      </Panel>
    </>
  );
}

export function Docs() {
  return (
    <>
      <PageHeader title="Docs" about="Quick start, shortcuts and responsible use." />
      <Panel title="Quick start">
        <Copyable label="Train, then open Studio" text={"microdet train --data data.yaml --model microdet-n --output runs/train\nmicrodet studio --model runs/train/weights/best.pt"} />
        <Copyable label="Detect from the command line" text="microdet predict --model best.pt --source image.jpg" />
        <p>Full CLI and Python documentation: <code>docs/USAGE.md</code> in the repository, or <code>microdet --help</code>. The HTTP API is described at <a href="/api/docs">/api/docs</a>.</p>
      </Panel>
      <Panel title="Keyboard shortcuts">
        <dl><dt>Tab / Shift+Tab</dt><dd>Move focus</dd><dt>Arrow keys (image viewer)</dt><dd>Pan</dd><dt>+ / − / 0</dt><dd>Zoom in, out, fit</dd><dt>Enter or Space (result row)</dt><dd>Highlight its box</dd><dt>Esc</dt><dd>Close dialogs</dd></dl>
      </Panel>
      <Panel title="Responsible use"><p>Detections are categories, not identities, and can be wrong or missing. Keep human oversight; do not use them for targeting, tracking people or automated enforcement.</p></Panel>
    </>
  );
}

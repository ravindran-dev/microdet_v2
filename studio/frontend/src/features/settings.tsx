import type { Theme } from "../app.tsx";
import { Copyable, Field, Metric, Panel } from "../components.tsx";
import { save } from "../lib/api.ts";
import { useStudio } from "../state.ts";

export function Settings() {
  const { theme, setTheme, overview, models } = useStudio();
  // Deliberately excludes paths, file names, tokens and media.
  const diagnostics = () => ({
    ...overview, registry: overview?.registry.map((m) => ({ id: m.id, installed: m.installed })),
    models: models.map((m) => ({ architecture: m.architecture, backend: m.backend, device: m.device, precision: m.precision, classes: m.names.length })),
    browser: navigator.userAgent,
  });
  return (
    <>
      <Panel title="Appearance">
        <Field label="Theme" hint="Reduced motion follows your system setting.">{(id) => <select id={id} value={theme} onChange={(e) => setTheme(e.target.value as Theme)}><option>system</option><option>light</option><option>dark</option></select>}</Field>
        <button type="button" onClick={() => { localStorage.clear(); setTheme("system"); }}>Clear saved preferences</button>
      </Panel>
      <Panel title="Runtime">
        <div className="metrics">
          <Metric label="Mode" value={overview?.mode} />
          <Metric label="GPU" value={overview?.gpu} />
          <Metric label="Browser-local inference (ONNX Runtime Web)" value="not implemented" />
        </div>
        <p className="muted">The device is chosen when the server starts: <code>microdet studio --model best.pt --device cpu</code>. The model cache and output folders are managed on the server.</p>
        <button type="button" onClick={() => save("microdet-diagnostics.json", new Blob([JSON.stringify(diagnostics(), null, 2)], { type: "application/json" }))}>Export redacted diagnostics</button>
      </Panel>
      <Panel title="Privacy">
        <p>Uploads for image, video preview and camera detection are decoded in memory and not saved. Only theme preference (and a session API token, if used) is stored in this browser. Jobs you start write files inside the workspace folder.</p>
      </Panel>
    </>
  );
}

export function Docs() {
  return (
    <>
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

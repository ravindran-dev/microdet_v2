import { useEffect, useState } from "react";
import { Badge, Empty, Metric, Panel } from "../components.tsx";
import { api } from "../lib/api.ts";
import type { Job } from "../lib/types.ts";
import { useStudio } from "../state.ts";

export function Home() {
  const { overview, models, navigate, path } = useStudio();
  const [jobs, setJobs] = useState<Job[]>([]);
  useEffect(() => {
    if (path === "/" && overview?.tools) api.jobs().then(setJobs).catch(() => setJobs([]));
  }, [path, overview]);
  const steps = [
    { title: "1. Choose a model", done: models.length > 0, text: "Load a local .pt or .onnx file. No weights are published for download yet.", to: "/models", action: "Open model zoo" },
    { title: "2. Select a local image", done: false, text: "Files are processed by your own server and not saved.", to: "/detect", action: "Open detection" },
    { title: "3. Run detection", done: false, text: "Inspect boxes, scores and timing, then export them.", to: "/detect", action: "Detect" },
  ];
  return (
    <>
      <div className="cards">
        {steps.map((s) => (
          <Panel key={s.title} title={s.title}>
            <p>{s.done ? "✔ Ready. " : ""}{s.text}</p>
            <button type="button" className={s.done ? "" : "primary"} onClick={() => navigate(s.to)}>{s.action}</button>
          </Panel>
        ))}
      </div>
      <Panel title="Runtime readiness">
        <div className="metrics">
          <Metric label="Models loaded" value={overview ? overview.loaded_models : null} />
          <Metric label="Installed registry models" value={overview?.registry.filter((m) => m.installed).length} />
          <Metric label="GPU" value={overview?.gpu} />
          <Metric label="Python / torch" value={overview && `${overview.python} / ${overview.torch}`} />
        </div>
      </Panel>
      <Panel title="Jobs in this server session">
        {jobs.length === 0 ? <Empty>No jobs have been run since the server started.</Empty> : (
          <ul className="job-list">{jobs.slice(0, 6).map((j) => <li key={j.id}><Badge status={j.status} /> {j.type} <code>{j.id}</code></li>)}</ul>
        )}
      </Panel>
    </>
  );
}

import { flushSync } from "react-dom";
import { Badge, Empty, Metric, PageHeader } from "../components.tsx";
import { Icon } from "../icons.tsx";
import { useStudio } from "../state.ts";

export function Home() {
  const { overview, models, jobs, navigate } = useStudio();
  const selectImage = () => {
    flushSync(() => navigate("/detect?mode=image"));
    document.getElementById("image-input")?.click(); // same user gesture, so the file dialog may open
  };
  return (
    <>
      <PageHeader title="Overview" about="Local-first object detection. Choose a model, load local media and inspect the results.">
        <button type="button" className="primary" onClick={() => navigate("/detect")}><Icon name="play" />Open detection</button>
      </PageHeader>
      <div className="steps">
        <section className="panel step">
          <div className="panel-head"><h2>1. Choose a model</h2>{models.length > 0 && <span className="badge succeeded"><Icon name="check" size={13} />Ready</span>}</div>
          <p>Load a local <code>.pt</code> or <code>.onnx</code> file. No weights are published for download yet.</p>
          <button type="button" className={models.length ? "" : "primary"} onClick={() => navigate("/models")}>Open model zoo</button>
        </section>
        <section className="panel step">
          <div className="panel-head"><h2>2. Select a local image</h2></div>
          <p>Files are processed by your own server and are not saved or sent anywhere else.</p>
          <button type="button" onClick={selectImage}><Icon name="image" />Select local image</button>
        </section>
        <section className="panel step">
          <div className="panel-head"><h2>3. Run detection</h2></div>
          <p>Inspect boxes, confidence scores and measured timing, then export the results.</p>
          <button type="button" className={models.length ? "primary" : ""} onClick={() => navigate("/detect")}>Detect</button>
        </section>
      </div>
      <section className="panel">
        <div className="panel-head"><h2>Runtime readiness</h2>
          {overview && <span className={`badge ${overview.gpu ? "succeeded" : ""}`}>{overview.gpu ? "GPU available" : "CPU only"}</span>}</div>
        <div className="metrics tiles">
          <Metric label="Models loaded" value={overview ? overview.loaded_models : null} />
          <Metric label="Installed registry models" value={overview?.registry.filter((m) => m.installed).length} />
          <Metric label="GPU" value={overview?.gpu} />
          <Metric label="Python / torch" value={overview && `${overview.python} / ${overview.torch}`} />
        </div>
      </section>
      <section className="panel">
        <div className="panel-head"><h2>Jobs in this server session</h2>{overview?.tools && <span className="muted mono">{jobs.length} total</span>}</div>
        {jobs.length === 0 ? (
          <Empty icon="terminal"><p>No jobs have been run since the server started.</p><small>Training, validation, benchmark and export jobs appear here with their status.</small></Empty>
        ) : (
          <ul className="job-list">{jobs.slice(0, 6).map((j) => (
            <li key={j.id}><Badge status={j.status} /><strong>{j.type}</strong><code>{j.id}</code><span className="spacer" />
              <span className="muted mono">{j.seconds == null ? "" : `${j.seconds.toFixed(1)} s`}</span></li>))}</ul>
        )}
      </section>
    </>
  );
}

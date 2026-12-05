import { useEffect, useRef, useState } from "react";
import { Empty, ErrorPanel, Field, Metric, Panel, Slider } from "../components.tsx";
import { save } from "../lib/api.ts";
import { toCsv } from "../lib/export.ts";
import type { Prediction } from "../lib/types.ts";
import { useStudio } from "../state.ts";
import { detect } from "../lib/runtime.ts";
import { RuntimePicker, useActiveModel } from "./runtime.tsx";
import { drawDetections } from "./canvas.tsx";
import { JobRunner } from "./jobs.tsx";

const STYLE = { boxes: true, labels: true, opacity: 1, selected: -1 };
const MAX_VIDEO = 500 * 1024 * 1024;
const MAX_FRAMES = 3000;

/** Copy the current video frame to `canvas` and return it as a JPEG. */
function grab(video: HTMLVideoElement, canvas: HTMLCanvasElement): Promise<Blob> {
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d")!.drawImage(video, 0, 0);
  return new Promise((ok, fail) => canvas.toBlob((b) => (b ? ok(b) : fail(new Error("Cannot read this frame"))), "image/jpeg", 0.92));
}

function overlay(canvas: HTMLCanvasElement, result: Prediction) {
  drawDetections(canvas.getContext("2d")!, result.detections, canvas.width, canvas.height, Math.max(1, canvas.width / 800), STYLE);
}

const classCounts = (r: Prediction | null) => Object.entries(
  (r?.detections ?? []).reduce<Record<string, number>>((m, d) => ({ ...m, [d.class_name]: (m[d.class_name] ?? 0) + 1 }), {}),
).map(([k, v]) => `${k}: ${v}`).join(", ") || "none";

export function Video() {
  const { overview, runtime, model: serverModel } = useStudio();
  const model = useActiveModel();
  const video = useRef<HTMLVideoElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const control = useRef({ cancel: false, paused: false, abort: new AbortController() });
  const [url, setUrl] = useState("");
  const [name, setName] = useState("");
  const [conf, setConf] = useState(0.25);
  const [rate, setRate] = useState(2);
  const [state, setState] = useState("idle");
  const [error, setError] = useState("");
  const [progress, setProgress] = useState({ done: 0, total: 0, fps: 0, latency: 0 });
  const [last, setLast] = useState<Prediction | null>(null);
  const frames = useRef<{ frame: number; time_s: number; result: Prediction }[]>([]);

  useEffect(() => () => { control.current.cancel = true; control.current.abort.abort(); }, []);
  useEffect(() => () => { if (url) URL.revokeObjectURL(url); }, [url]);

  function open(file?: File) {
    if (!file) return;
    if (file.size > MAX_VIDEO) return setError("The video is larger than 500 MB.");
    control.current.cancel = true;
    frames.current = [];
    setError(""); setState("idle"); setLast(null); setName(file.name); setUrl(URL.createObjectURL(file));
  }

  const seek = (v: HTMLVideoElement, t: number) => new Promise<void>((ok, fail) => {
    const timer = setTimeout(() => fail(new Error("The browser could not seek in this video")), 10000);
    v.addEventListener("seeked", () => { clearTimeout(timer); ok(); }, { once: true });
    v.currentTime = t;
  });

  async function run() {
    const v = video.current!;
    if (!model || !Number.isFinite(v.duration)) return setError("This video has no known duration; process it on the server below.");
    const total = Math.min(MAX_FRAMES, Math.floor(v.duration * rate) + 1);
    const mine = { cancel: false, paused: false, abort: new AbortController() };
    control.current = mine;
    frames.current = [];
    setState("running"); setError(""); v.pause();
    const started = performance.now();
    let waited = 0;
    try {
      for (let i = 0; i < total && !mine.cancel; i++) {
        const pausedAt = performance.now();
        while (mine.paused && !mine.cancel) await new Promise((r) => setTimeout(r, 100));
        waited += performance.now() - pausedAt;
        const time = Math.min(i / rate, Math.max(0, v.duration - 0.001));
        await seek(v, time);
        const blob = await grab(v, canvas.current!);
        const t0 = performance.now();
        const result = await detect(runtime, model.id, blob, "frame.jpg", { conf }, mine.abort.signal);
        overlay(canvas.current!, result);
        frames.current.push({ frame: i, time_s: Number(time.toFixed(3)), result }); // only detections are kept, not pixels
        setLast(result);
        setProgress({ done: i + 1, total, fps: (i + 1) / ((performance.now() - started - waited) / 1000), latency: performance.now() - t0 });
      }
      setState(mine.cancel ? "cancelled" : "completed");
    } catch (e) {
      if (mine.cancel) return setState("cancelled");
      setState("failed"); setError((e as Error).message);
    }
  }

  const stem = name.replace(/\.[^.]+$/, "");
  const jsonl = () => frames.current.map((f) => JSON.stringify({ sample: f.frame, time_s: f.time_s, detections: f.result.detections })).join("\n") + "\n";
  const csv = () => toCsv([["sample", "time_s", "class_id", "class_name", "score", "x1_px", "y1_px", "x2_px", "y2_px"],
    ...frames.current.flatMap((f) => f.result.detections.map((d) => [f.frame, f.time_s, d.class_id, d.class_name, d.score, ...d.xyxy_original_pixels]))]);
  const running = state === "running" || state === "paused";
  return (
    <>
      <div className="workspace">
        <section className="panel">
          <div className="bar">
            <label className="button">Open video<input className="sr" type="file" accept="video/*" disabled={running} onChange={(e) => open(e.target.files?.[0])} /></label>
            <span className="mono muted">{name || "No file selected"}</span><span className="spacer" />
            <button type="button" className="primary" disabled={!url || !model || running} onClick={run}>Run sampled preview</button>
            <button type="button" disabled={!running} onClick={() => { control.current.paused = !control.current.paused; setState(control.current.paused ? "paused" : "running"); }}>{state === "paused" ? "Resume" : "Pause"}</button>
            <button type="button" disabled={!running} onClick={() => { control.current.cancel = true; control.current.abort.abort(); }}>Cancel</button>
          </div>
          {url ? <video ref={video} src={url} controls={!running} muted playsInline preload="auto" onError={() => setError("This browser cannot decode the video. Process it on the server below.")} />
            : <Empty>Open a local video. Sampled frames are processed one at a time by {model?.where ?? "the selected runtime"}.</Empty>}
          <canvas ref={canvas} className="frame" role="img" aria-label="Latest processed frame with detections" hidden={!last} />
          {error && <ErrorPanel message={error} />}
          <div className="bar">
            <button type="button" disabled={!last || running} onClick={() => save(`${stem}.jsonl`, new Blob([jsonl()], { type: "application/x-ndjson" }))}>Export per-sample JSONL</button>
            <button type="button" disabled={!last || running} onClick={() => save(`${stem}.csv`, new Blob([csv()], { type: "text/csv" }))}>Export CSV</button>
          </div>
        </section>
        <aside className="panel">
          <h2>Preview settings</h2>
          <RuntimePicker />
          <Slider label="Confidence" min={0.05} max={0.95} step={0.01} value={conf} onChange={setConf} />
          <Field label="Samples per second of video" hint={`At most ${MAX_FRAMES} samples. Frames between samples are skipped.`}>
            {(id) => <input id={id} type="number" min={0.1} max={30} step={0.5} value={rate} disabled={running} onChange={(e) => setRate(Math.min(30, Math.max(0.1, Number(e.target.value) || 1)))} />}
          </Field>
          <p role="status" className="muted">State: {state}</p>
          {progress.total > 0 && <progress max={progress.total} value={progress.done} aria-label="Processing progress" />}
          <div className="metrics">
            <Metric label="Samples" value={`${progress.done}/${progress.total}`} />
            <Metric label="Processed samples/s (end to end)" value={progress.fps ? progress.fps.toFixed(2) : null} />
            <Metric label="Round trip" value={progress.latency ? `${progress.latency.toFixed(0)} ms` : null} />
            <Metric label="Forward" value={last ? `${last.timing_ms.forward.toFixed(2)} ms` : null} />
          </div>
          <p>Current counts: {classCounts(last)}</p>
        </aside>
      </div>
      {overview?.tools && (
        <Panel title="Annotated video (full processing on the server)">
          <p className="muted">Processes every Nth frame of a file inside the workspace and writes an MP4 without audio, plus per-frame detections.</p>
          <JobRunner type="video" prefill={{ model: serverModel?.file ?? "" }} />
        </Panel>
      )}
    </>
  );
}

export function Camera() {
  const { runtime } = useStudio();
  const model = useActiveModel();
  const video = useRef<HTMLVideoElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const stream = useRef<MediaStream | null>(null);
  const session = useRef(0);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [device, setDevice] = useState("");
  const [live, setLive] = useState(false);
  const [error, setError] = useState("");
  const [conf, setConf] = useState(0.25);
  const confRef = useRef(conf);
  confRef.current = conf;
  const [last, setLast] = useState<Prediction | null>(null);
  const [fps, setFps] = useState(0);

  function stop() {
    session.current++;
    stream.current?.getTracks().forEach((t) => t.stop());
    stream.current = null;
    setLive(false);
  }
  useEffect(() => {
    addEventListener("pagehide", stop);
    return () => { removeEventListener("pagehide", stop); stop(); };
  }, []);
  useEffect(() => stop(), [model?.id, runtime]);

  async function start(deviceId = device) {
    stop();
    setError("");
    if (!model) return;
    const mine = session.current;
    try {
      if (!navigator.mediaDevices) throw new Error("Camera access needs localhost or HTTPS.");
      const media = await navigator.mediaDevices.getUserMedia({ video: deviceId ? { deviceId: { exact: deviceId } } : true, audio: false });
      if (mine !== session.current) return media.getTracks().forEach((t) => t.stop());
      stream.current = media;
      media.getVideoTracks()[0].addEventListener("ended", () => { stop(); setError("The camera disconnected."); });
      video.current!.srcObject = media;
      await video.current!.play();
      setLive(true);
      setDevices((await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput"));
      const buffer = document.createElement("canvas");
      const times: number[] = [];
      while (mine === session.current) {
        // One request in flight; the next one takes the newest frame, so nothing queues up.
        const blob = await grab(video.current!, buffer);
        const result = await detect(runtime, model.id, blob, "camera.jpg", { conf: confRef.current });
        if (mine !== session.current) break;
        const c = canvas.current!;
        c.width = buffer.width; c.height = buffer.height;
        c.getContext("2d")!.drawImage(buffer, 0, 0);
        overlay(c, result);
        setLast(result);
        times.push(performance.now());
        if (times.length > 20) times.shift();
        if (times.length > 1) setFps(((times.length - 1) * 1000) / (times.at(-1)! - times[0]));
      }
    } catch (e) {
      if (mine !== session.current) return;
      stop();
      const err = e as Error;
      setError(err.name === "NotAllowedError" ? "Camera permission was denied. Allow it in the browser's site settings, then press Start again."
        : err.name === "NotFoundError" ? "No camera was found." : err.message);
    }
  }

  return (
    <div className="workspace">
      <section className="panel">
        <div className="bar">
          <button type="button" className="primary" disabled={!model || live} onClick={() => start()}>Start camera</button>
          <button type="button" disabled={!live} onClick={stop}>Stop</button>
          {live && <span className="badge live" role="status">● LIVE</span>}
        </div>
        <video ref={video} muted playsInline hidden />
        <canvas ref={canvas} className="frame" role="img" aria-label="Camera frame with detections" hidden={!live} />
        {!live && <Empty>The camera is off. Permission is requested only when you press Start. Frames are processed by {model?.where ?? "the selected runtime"} and are not recorded.</Empty>}
        {error && <ErrorPanel message={error} />}
      </section>
      <aside className="panel">
        <h2>Camera</h2>
        <RuntimePicker />
        <Field label="Device">{(id) => <select id={id} value={device} onChange={(e) => { setDevice(e.target.value); if (live) start(e.target.value); }}>
          <option value="">default camera</option>{devices.map((d, i) => <option key={d.deviceId} value={d.deviceId}>{d.label || `camera ${i + 1}`}</option>)}</select>}</Field>
        <Slider label="Confidence" min={0.05} max={0.95} step={0.01} value={conf} onChange={setConf} />
        <div className="metrics">
          <Metric label="Input" value={live && last ? `${last.original_shape[1]}×${last.original_shape[0]}` : null} />
          <Metric label="Effective FPS (measured)" value={live && fps ? fps.toFixed(1) : null} />
          <Metric label="Forward" value={last ? `${last.timing_ms.forward.toFixed(2)} ms` : null} />
          <Metric label="Runtime" value={model?.label ?? null} />
        </div>
        <p>Current counts: {live ? classCounts(last) : "none"}</p>
        <p className="muted">Categories only: no identification or tracking. Detections can be missed or false.</p>
      </aside>
    </div>
  );
}

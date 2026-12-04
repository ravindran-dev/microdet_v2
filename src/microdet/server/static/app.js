"use strict";
const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const ctx = canvas.getContext("2d");
const RUN_FLOOR = 0.05; // run once at a low threshold; the slider then filters without re-running
const state = { models: [], file: null, bitmap: null, result: null, selected: -1, controller: null };

const visible = () => (state.result ? state.result.detections.filter((d) => d.score >= Number($("conf").value)) : []);
const color = (id) => `hsl(${(170 + id * 222.5) % 360} 75% 55%)`;

function say(message, isError = false) {
  $("status").textContent = message;
  $("status").className = isError ? "error" : "muted";
}

function draw() {
  if (!state.bitmap) return;
  const { width, height } = state.bitmap;
  canvas.width = width;
  canvas.height = height;
  canvas.style.display = "block";
  $("empty").hidden = true;
  ctx.drawImage(state.bitmap, 0, 0);
  // Line width and text are sized in screen pixels so they stay legible at any zoom.
  const unit = width / Math.max(1, canvas.getBoundingClientRect().width);
  visible().forEach((d, i) => {
    const [x1, y1, x2, y2] = d.xyxy_original_pixels;
    if ($("boxes").checked) {
      ctx.lineWidth = (i === state.selected ? 4 : 2) * unit;
      ctx.strokeStyle = color(d.class_id);
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    }
    if ($("labels").checked) {
      const text = `${d.class_name} ${d.score.toFixed(2)}`;
      ctx.font = `${12 * unit}px system-ui, sans-serif`;
      const w = ctx.measureText(text).width + 6 * unit;
      const h = 16 * unit;
      const x = Math.max(0, Math.min(x1, width - w));
      const y = y1 - h >= 0 ? y1 - h : Math.min(y1, height - h);
      ctx.fillStyle = color(d.class_id);
      ctx.fillRect(x, y, w, h);
      ctx.fillStyle = "#000";
      ctx.fillText(text, x + 3 * unit, y + 12 * unit);
    }
  });
}

function render() {
  const rows = $("rows");
  rows.replaceChildren();
  visible().forEach((d, i) => {
    const tr = document.createElement("tr");
    tr.tabIndex = 0;
    tr.setAttribute("aria-selected", String(i === state.selected));
    for (const value of [d.class_name, d.score.toFixed(3), d.xyxy_original_pixels.map(Math.round).join(", ")]) {
      const td = document.createElement("td");
      td.textContent = value;
      tr.append(td);
    }
    const select = () => { state.selected = i; render(); rows.children[i].focus(); };
    tr.addEventListener("click", select);
    tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(); } });
    rows.append(tr);
  });
  if (state.result) {
    const count = visible().length;
    const t = state.result.timing_ms;
    $("summary").textContent = count
      ? `${count} detection(s). Forward ${t.forward} ms, postprocess ${t.postprocess} ms on ${state.result.device}.`
      : "No detections above this confidence. That does not prove the image contains no objects; the model only knows its listed classes.";
  } else {
    $("summary").textContent = "Nothing has been run yet.";
  }
  for (const id of ["save-image", "save-json", "save-csv"]) $(id).disabled = !state.result;
  draw();
}

function reset() {
  state.result = null;
  state.selected = -1;
  render();
}

async function open(file) {
  if (!file) return;
  if (file.size > 15 * 1024 * 1024) return say("The image is larger than 15 MB.", true);
  try {
    state.bitmap = await createImageBitmap(file);
  } catch {
    return say("This file could not be decoded as an image.", true);
  }
  state.file = file;
  $("filename").textContent = `${file.name} (${state.bitmap.width}×${state.bitmap.height})`;
  $("run").disabled = !state.models.length;
  say("Ready.");
  reset();
}

function headers() {
  const token = $("token").value;
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function run() {
  if (!state.file) return;
  const form = new FormData();
  form.append("file", state.file);
  form.append("model", $("model").value);
  form.append("conf", String(RUN_FLOOR));
  form.append("iou", $("iou").value);
  state.controller = new AbortController();
  $("run").disabled = true;
  $("cancel").hidden = false;
  say("Running detection…");
  try {
    const response = await fetch("/api/v1/predict", { method: "POST", body: form, headers: headers(), signal: state.controller.signal });
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || (typeof body.detail === "string" ? body.detail : `HTTP ${response.status}`));
    state.result = body;
    state.selected = -1;
    say("Complete.");
    render();
  } catch (error) {
    say(error.name === "AbortError" ? "Cancelled waiting for the result." : `Failed: ${error.message}`, error.name !== "AbortError");
  } finally {
    $("run").disabled = false;
    $("cancel").hidden = true;
  }
}

function download(name, blob) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

const filtered = () => ({ ...state.result, confidence_filter: Number($("conf").value), detections: visible() });
const csvCell = (v) => {
  let text = String(v);
  if (/^[=+\-@]/.test(text) && typeof v === "string") text = `'${text}`; // block spreadsheet formulas
  return `"${text.replaceAll('"', '""')}"`;
};

function showModel() {
  const model = state.models.find((m) => m.id === $("model").value);
  $("runtime").textContent = model ? `Local server · ${model.backend} · ${model.device} · ${model.precision}` : "No model loaded";
  $("warning").hidden = !model?.warnings.length;
  $("warning").textContent = model ? model.warnings.join(" ") : "";
}

async function loadModels() {
  try {
    const response = await fetch("/api/v1/models", { headers: headers() });
    if (response.status === 401) {
      $("token-field").hidden = false;
      $("runtime").textContent = "Token required";
      return;
    }
    state.models = (await response.json()).models;
    $("model").replaceChildren(...state.models.map((m) => new Option(`${m.id} (${m.names.join(", ")})`, m.id)));
    showModel();
    $("run").disabled = !(state.file && state.models.length);
    if (!state.models.length) say("Restart with: microdet studio --model path/to/best.pt", true);
  } catch {
    say("The local server is not reachable.", true);
  }
}

$("file").addEventListener("change", (e) => open(e.target.files[0]));
$("run").addEventListener("click", run);
$("cancel").addEventListener("click", () => state.controller?.abort());
$("model").addEventListener("change", () => { showModel(); reset(); });
$("token").addEventListener("change", loadModels);
$("conf").addEventListener("input", () => { $("conf-out").textContent = Number($("conf").value).toFixed(2); state.selected = -1; render(); });
$("iou").addEventListener("input", () => {
  $("iou-out").textContent = Number($("iou").value).toFixed(2);
  if (state.result) { reset(); say("NMS IoU changed: run detection again."); }
});
$("boxes").addEventListener("change", draw);
$("labels").addEventListener("change", draw);
window.addEventListener("resize", draw);
canvas.addEventListener("click", (e) => {
  const r = canvas.getBoundingClientRect();
  const x = ((e.clientX - r.left) * canvas.width) / r.width;
  const y = ((e.clientY - r.top) * canvas.height) / r.height;
  let best = -1;
  let area = Infinity;
  visible().forEach((d, i) => {
    const [x1, y1, x2, y2] = d.xyxy_original_pixels;
    if (x >= x1 && x <= x2 && y >= y1 && y <= y2 && (x2 - x1) * (y2 - y1) < area) { best = i; area = (x2 - x1) * (y2 - y1); }
  });
  state.selected = best;
  render();
});
const drop = $("drop");
for (const type of ["dragover", "dragenter"]) drop.addEventListener(type, (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); open(e.dataTransfer.files[0]); });
$("save-image").addEventListener("click", () => canvas.toBlob((b) => download("annotated.png", b)));
$("save-json").addEventListener("click", () => download("detections.json", new Blob([JSON.stringify(filtered(), null, 2)], { type: "application/json" })));
$("save-csv").addEventListener("click", () => {
  const lines = [["class_id", "class_name", "score", "x1", "y1", "x2", "y2"], ...visible().map((d) => [d.class_id, d.class_name, d.score, ...d.xyxy_original_pixels])];
  download("detections.csv", new Blob([lines.map((l) => l.map(csvCell).join(",")).join("\n")], { type: "text/csv" }));
});
const themes = ["system", "light", "dark"];
function setTheme(name) {
  if (name === "system") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = name;
  $("theme").textContent = `Theme: ${name}`;
  localStorage.setItem("microdet-theme", name);
}
$("theme").addEventListener("click", () => setTheme(themes[(themes.indexOf(localStorage.getItem("microdet-theme") || "system") + 1) % 3]));
setTheme(localStorage.getItem("microdet-theme") || "system");
loadModels();

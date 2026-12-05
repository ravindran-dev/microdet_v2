"""Studio's tool service: bounded background jobs, workspace-confined paths and dataset browsing."""

import asyncio
import uuid
from collections import deque
from pathlib import Path

from ..errors import ConfigError, MissingInputError
from ..forms import BY_KEY, DEVICE, Field, Panel, build_args, tables
from ..jobs import CANCELLED, FINISHED, QUEUED, Job, command_line

MAX_PENDING = 5
MAX_HISTORY = 40

# Tools that only make sense in the browser, beside the ones shared with the TUI.
EXTRA = (
    Panel(
        "video",
        "Process video",
        ("predict",),
        (
            Field("model", "Model file", required=True, kind="path"),
            Field("source", "Video file", required=True, kind="path", hint="inside the workspace"),
            Field("conf", "Confidence", "0.25", kind="float"),
            Field("vid_stride", "Process every Nth frame", "1", kind="int"),
            Field("output", "Output folder", "runs/studio-video", kind="path"),
            DEVICE,
        ),
        "Processes the file on this machine. The annotated video has no audio.",
    ),
    Panel(
        "dataset_validate",
        "Validate dataset",
        ("dataset", "validate"),
        (Field("data", "Dataset file", required=True, kind="path"),),
        "Checks images, boxes and duplicates. Nothing is modified.",
    ),
    Panel(
        "dataset_split",
        "Split dataset",
        ("dataset", "split"),
        (
            Field("data", "COCO annotations", required=True, kind="path"),
            Field("images", "Image folder", required=True, kind="path"),
            Field("output", "Output folder", required=True, kind="path"),
            Field("seed", "Seed", "42", kind="int"),
            Field("hamming", "Near-duplicate distance", "10", kind="int"),
        ),
        "Writes new split files. The source annotations are never changed.",
    ),
)
PANELS = {**{k: v for k, v in BY_KEY.items() if k not in ("predict", "doctor")}, **{p.key: p for p in EXTRA}}


class Workspace:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def resolve(self, value) -> Path:
        """Resolve a client-supplied path, refusing anything outside the workspace."""
        path = (self.root / str(value)).resolve()
        if not path.is_relative_to(self.root):
            raise ConfigError("Paths must stay inside the Studio workspace folder")
        return path

    def relative(self, path) -> str:
        """Workspace-relative form of a path, or just the file name if it lives elsewhere."""
        path = Path(path).resolve()
        return path.relative_to(self.root).as_posix() if path.is_relative_to(self.root) else path.name

    def hide(self, value):
        """Replace the absolute workspace prefix in outgoing data."""
        if isinstance(value, str):
            return value.replace(str(self.root) + "/", "").replace(str(self.root), ".")
        if isinstance(value, list):
            return [self.hide(v) for v in value]
        if isinstance(value, dict):
            return {k: self.hide(v) for k, v in value.items()}
        return value

    def confine(self, panel: Panel, values: dict) -> dict:
        unknown = set(values) - {f.key for f in panel.fields}
        if unknown:
            raise ConfigError(f"Unknown fields: {', '.join(sorted(unknown))}")
        out = {}
        for f in panel.fields:
            value = str(values.get(f.key, f.default) or "").strip()
            looks_like_path = f.kind == "path" or (f.key == "model" and any(c in value for c in "/\\."))
            if value and looks_like_path:
                value = str(self.resolve(value))
            out[f.key] = value
        return out


class JobManager:
    """One job runs at a time; a few more may wait."""

    def __init__(self, workspace: Workspace):
        self.workspace = workspace
        self.records = {}
        self._lock = asyncio.Lock()
        self._tasks = set()

    def submit(self, kind, values) -> dict:
        panel = PANELS.get(kind)
        if panel is None:
            raise ConfigError(f"Unknown job type {kind!r}")
        args = build_args(panel, self.workspace.confine(panel, values))
        if sum(r["job"].status not in FINISHED for r in self.records.values()) >= MAX_PENDING:
            raise ConfigError("Too many unfinished jobs; cancel one or wait")
        finished = [k for k, r in self.records.items() if r["job"].status in FINISHED]
        for key in finished[: max(0, len(self.records) - MAX_HISTORY + 1)]:
            del self.records[key]
        job_id = uuid.uuid4().hex[:12]
        record = {"id": job_id, "type": kind, "job": Job(args), "log": deque(maxlen=500), "lines": 0}
        self.records[job_id] = record
        task = asyncio.create_task(self._run(record))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return self.describe(job_id)

    async def _run(self, record):
        job = record["job"]
        async with self._lock:
            if job.status in FINISHED:
                return

            def line(text):
                record["log"].append(self.workspace.hide(text))
                record["lines"] += 1

            await job.run(on_line=line)

    def get(self, job_id):
        if job_id not in self.records:
            raise MissingInputError("Unknown job")
        return self.records[job_id]

    def cancel(self, job_id):
        job = self.get(job_id)["job"]
        job.cancel()
        if job.status == QUEUED:
            job.status = CANCELLED
        return self.describe(job_id)

    def artifacts(self, job_id) -> list:
        """Files a finished job produced inside the workspace."""
        record = self.get(job_id)
        result = record["job"].result
        if record["job"].status not in FINISHED or not isinstance(result, dict):
            return []
        names = list(result.get("saved", []))
        if record["type"] == "export" and result.get("file"):
            target = next((a.split("=", 1)[1] for a in record["job"].args if a.startswith("--output=")), None)
            model = next((a.split("=", 1)[1] for a in record["job"].args if a.startswith("--model=")), "")
            onnx = Path(target) if target else Path(model).with_suffix(".onnx")
            names += [str(onnx), str(onnx.with_suffix(".json"))]
        if record["type"] == "video" and result.get("output"):
            names.append(str(Path(result["output"]) / "detections.jsonl"))
        found = []
        for name in names:
            path = Path(name).resolve() if Path(name).is_absolute() else (self.workspace.root / name).resolve()
            if path.is_relative_to(self.workspace.root) and path.is_file():
                found.append(path)
        return found

    def describe(self, job_id, log=False) -> dict:
        record = self.get(job_id)
        job = record["job"]
        out = {
            "id": job_id,
            "type": record["type"],
            "status": job.status,
            "phase": record["log"][-1] if record["log"] else None,
            "error": self.workspace.hide(job.error),
            "seconds": job.seconds,
            "command": self.workspace.hide(command_line(job.args)),
            "artifacts": [p.name for p in self.artifacts(job_id)],
        }
        if log:
            out["log"] = list(record["log"])
            out["result"] = self.workspace.hide(job.result)
            key = "predict" if record["type"] == "video" else record["type"]
            try:
                out["tables"] = [
                    {"title": t, "columns": list(c), "rows": [list(r) for r in rows]}
                    for t, c, rows in tables(key, out["result"])
                ]
            except (KeyError, TypeError):
                out["tables"] = []
        return out

    async def shutdown(self):
        for record in self.records.values():
            record["job"].cancel()
            record["job"].kill()
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)


def dataset_summary(workspace: Workspace, path, split="train") -> dict:
    from collections import Counter

    from ..data import load_data_config
    from ..data.config import read_coco

    config = load_data_config(workspace.resolve(path))
    splits = {}
    for name, entry in config.splits.items():
        coco = read_coco(entry.annotations)
        splits[name] = {"images": len(coco["images"]), "annotations": len(coco["annotations"])}
    coco = read_coco(config.split(split).annotations)
    names = dict(zip(config.category_ids, config.names))
    histogram = Counter(names[a["category_id"]] for a in coco["annotations"])
    return {
        "names": config.names,
        "splits": splits,
        "split": split,
        "histogram": [{"name": n, "count": histogram.get(n, 0)} for n in config.names],
    }


def dataset_preview(workspace: Workspace, path, split, index) -> bytes:
    """JPEG of one image with its annotations drawn."""
    import cv2
    import torch

    from ..data import load_data_config
    from ..data.config import read_coco
    from ..data.dataset import read_image
    from ..results import Results

    config = load_data_config(workspace.resolve(path))
    entry = config.split(split)
    coco = read_coco(entry.annotations)
    if not 0 <= index < len(coco["images"]):
        raise MissingInputError("Image index out of range")
    info = coco["images"][index]
    image_path = (entry.images / info["file_name"]).resolve()
    if not image_path.is_relative_to(workspace.root):
        raise ConfigError("Dataset images are outside the Studio workspace folder")
    image = read_image(image_path)[:, :, ::-1].copy()
    boxes, labels = [], []
    for a in coco["annotations"]:
        if a["image_id"] == info["id"]:
            x, y, w, h = a["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(config.category_ids.index(a["category_id"]))
    drawn = Results(
        image,
        torch.tensor(boxes).reshape(-1, 4),
        torch.ones(len(boxes)),
        torch.tensor(labels, dtype=torch.long),
        config.names,
    ).plot(labels=False)
    return cv2.imencode(".jpg", drawn)[1].tobytes()

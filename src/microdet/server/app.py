"""MicroDet Studio backend. Loopback by default; uploads are never written to disk."""

import contextlib
import hashlib
import hmac
import io
import os
import threading
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path

from .. import __version__
from ..errors import ConfigError, MicroDetError

STATIC = Path(__file__).parent / "static"
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
MAX_UPLOAD = 15 * 1024 * 1024
MAX_PIXELS = 40_000_000
MAX_BATCH = 8
ROUTES = ("detect", "models", "datasets", "train", "validate", "benchmarks", "export", "settings", "docs")


def create_app(model_paths=(), device="auto", *, local=True, token=None, requests_per_minute=120, workspace=None):
    try:
        from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
        from fastapi.responses import FileResponse, JSONResponse, Response
        from PIL import Image
    except ImportError as exc:
        raise ConfigError('Studio needs: pip install "microdet[web]"') from exc

    import numpy as np

    from ..api import MicroDet
    from ..predictor import Predictor
    from . import tools
    from .schemas import JobRequest, LoadModelRequest

    if not local and not token:
        raise ConfigError("Remote binding requires an API token in MICRODET_API_TOKEN")

    space = tools.Workspace(workspace or Path.cwd())
    models = {}

    def register(path):
        model = MicroDet(path)
        model_id, n = Path(path).stem, 1
        while model_id in models:
            n += 1
            model_id = f"{Path(path).stem}-{n}"
        backend = model.backend(device)
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        facts = {
            # Local mode: workspace-relative so tool forms can reuse it. Never an absolute path.
            "file": space.relative(path) if local else Path(path).name,
            "file_bytes": Path(path).stat().st_size,
            "sha256": digest,
            "parameters": model.info().get("parameters"),
        }
        models[model_id] = (model, Predictor(backend, model_id), facts)
        return model_id

    for path in model_paths:
        register(path)

    jobs = None

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        yield
        if jobs:
            await jobs.shutdown()

    app = FastAPI(title="MicroDet Studio", version=__version__, docs_url="/api/docs", redoc_url=None, lifespan=lifespan)
    jobs = tools.JobManager(space) if local else None
    slots = threading.BoundedSemaphore(2)
    inference_lock = threading.Lock()
    history = defaultdict(deque)

    def describe(model_id):
        _, predictor, facts = models[model_id]
        backend = predictor.backend
        return {
            "id": model_id,
            "names": backend.names,
            "input_shape": list(backend.input_size),
            "backend": backend.name,
            "device": str(backend.device),
            "precision": backend.precision,
            "fixed_input": not backend.dynamic_size,
            "warnings": backend.warnings,
            "architecture": backend.cfg.name,
            **facts,
        }

    def error(status, message, request_id):
        return JSONResponse({"error": message, "request_id": request_id}, status, {"x-request-id": request_id})

    @app.middleware("http")
    async def guard(request: Request, call_next):
        request_id = uuid.uuid4().hex[:12]
        host = request.headers.get("host", "")
        hostname = host.rsplit(":", 1)[0].strip("[]") if not host.endswith("]") else host.strip("[]")
        if local and hostname not in LOOPBACK | {"testserver"}:
            return error(400, "Unexpected Host header", request_id)
        if request.method == "POST":
            origin = request.headers.get("origin")
            if origin and origin.split("://", 1)[-1] != host:
                return error(403, "Cross-origin requests are not allowed", request_id)
            length = request.headers.get("content-length", "")
            if not length.isdigit():
                return error(411, "Content-Length is required", request_id)
            if int(length) > MAX_UPLOAD * (MAX_BATCH if request.url.path.endswith("/batch") else 1) + 65536:
                return error(413, "Upload is too large", request_id)
        if request.url.path.startswith("/api/v1/"):
            if token and not hmac.compare_digest(request.headers.get("authorization", ""), f"Bearer {token}"):
                return error(401, "Missing or invalid API token", request_id)
            if not local:
                now, seen = time.monotonic(), history[request.client.host if request.client else "?"]
                while seen and now - seen[0] > 60:
                    seen.popleft()
                if len(seen) >= requests_per_minute:
                    return error(429, "Rate limit exceeded", request_id)
                seen.append(now)
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        response.headers["x-content-type-options"] = "nosniff"
        if not request.url.path.startswith("/api/docs"):
            response.headers["content-security-policy"] = (
                # wasm-unsafe-eval lets ONNX Runtime Web compile its WebAssembly; it does not allow eval().
                "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; "
                "img-src 'self' blob: data:; media-src 'self' blob:; "
                "style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'"
            )
        return response

    def lookup(model_id):
        if model_id not in models:
            raise HTTPException(404, f"Unknown model {model_id!r}")
        return models[model_id]

    def decode(upload):
        data = upload.file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "Image is too large")
        try:
            with Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP", "BMP")) as probe:
                if probe.width * probe.height > MAX_PIXELS:
                    raise HTTPException(413, "Image has too many pixels")
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(415, "Not a supported image (JPEG, PNG, WebP or BMP)") from exc
        import cv2

        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(415, "The image could not be decoded")
        return image

    def run(model_id, uploads, conf, iou, max_det, imgsz=None, agnostic=False):
        predictor = lookup(model_id)[1]
        if not slots.acquire(blocking=False):
            raise HTTPException(429, "The server is busy; retry shortly")
        try:
            images = [decode(u) for u in uploads]
            with inference_lock:
                results = list(
                    predictor.run(images, conf=conf, iou=iou, max_det=max_det, imgsz=imgsz, agnostic_nms=agnostic)
                )
        except MicroDetError as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            slots.release()
        out = []
        for upload, result in zip(uploads, results):
            result.source = Path(upload.filename or "upload").name
            out.append(result.to_dict())
        return out

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__}

    @app.get("/ready")
    def ready():
        if not models:
            return JSONResponse({"ready": False, "reason": "No model loaded; restart with --model <file>"}, 503)
        return {"ready": True, "models": list(models)}

    @app.get("/api/v1/models")
    def list_models():
        return {"models": [describe(m) for m in models]}

    @app.get("/api/v1/models/{model_id}")
    def get_model(model_id: str):
        lookup(model_id)
        return describe(model_id)

    @app.post("/api/v1/predict")
    def predict(
        file: UploadFile = File(...),
        model: str = Form(...),
        conf: float = Form(0.25, ge=0, le=1),
        iou: float = Form(0.45, ge=0, le=1),
        max_det: int = Form(300, ge=1, le=1000),
        imgsz: int | None = Form(None, ge=32, le=2048),
        agnostic_nms: bool = Form(False),
    ):
        return run(model, [file], conf, iou, max_det, imgsz, agnostic_nms)[0]

    @app.post("/api/v1/predict/batch")
    def predict_batch(
        files: list[UploadFile] = File(...),
        model: str = Form(...),
        conf: float = Form(0.25, ge=0, le=1),
        iou: float = Form(0.45, ge=0, le=1),
        max_det: int = Form(300, ge=1, le=1000),
    ):
        if len(files) > MAX_BATCH:
            raise HTTPException(413, f"At most {MAX_BATCH} files per batch")
        return {"results": run(model, files, conf, iou, max_det)}

    @app.post("/api/v1/benchmark")
    def run_benchmark(model: str = Form(...), runs: int = Form(30, ge=1, le=200)):
        from ..benchmark import benchmark

        predictor = lookup(model)[1]
        if not slots.acquire(blocking=False):
            raise HTTPException(429, "The server is busy; retry shortly")
        try:
            with inference_lock:
                return benchmark(predictor.backend, warmup=5, runs=runs)
        finally:
            slots.release()

    def tool_service():
        if jobs is None:
            raise HTTPException(403, "Tools that read or write local files are disabled for remote access")
        return jobs

    def guarded(action):
        try:
            return action()
        except MicroDetError as exc:
            raise HTTPException(404 if exc.exit_code == 3 else 422, space.hide(str(exc))) from exc

    @app.get("/api/v1/overview")
    def overview():
        import platform

        import torch

        from .. import registry

        return {
            "version": __version__,
            "mode": "local server" if local else "remote server",
            "tools": jobs is not None,
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "loaded_models": len(models),
            "registry": [
                {k: e.get(k) for k in ("id", "published", "installed", "sha256")} for e in registry.entries().values()
            ],
        }

    @app.post("/api/v1/models/load")
    def load_model(body: LoadModelRequest):
        tool_service()

        def action():
            path = space.resolve(body.path)
            if path.suffix.lower() not in (".pt", ".ckpt", ".onnx") or not path.is_file():
                raise ConfigError("Choose an existing .pt, .ckpt or .onnx file inside the workspace")
            with inference_lock:
                return describe(register(path))

        return guarded(action)

    @app.delete("/api/v1/models/{model_id}")
    def unload_model(model_id: str, request: Request):
        tool_service()
        origin = request.headers.get("origin")
        if origin and origin.split("://", 1)[-1] != request.headers.get("host"):
            raise HTTPException(403, "Cross-origin requests are not allowed")
        lookup(model_id)
        del models[model_id]  # unloads only; the file is not deleted
        return {"unloaded": model_id}

    @app.get("/api/v1/tools")
    def list_tools():
        service = tool_service()
        assert service
        return {
            "tools": [
                {
                    "type": p.key,
                    "title": p.title,
                    "about": p.about,
                    "fields": [
                        {
                            "key": f.key,
                            "label": f.label,
                            "default": f.default,
                            "required": f.required,
                            "choices": list(f.choices),
                            "kind": f.kind,
                            "hint": f.hint,
                        }
                        for f in p.fields
                    ],
                }
                for p in tools.PANELS.values()
            ]
        }

    @app.post("/api/v1/jobs", status_code=202)
    async def create_job(body: JobRequest):
        service = tool_service()
        return guarded(lambda: service.submit(body.type, body.values))

    @app.get("/api/v1/jobs")
    async def list_jobs():
        service = tool_service()
        return {"jobs": [service.describe(k) for k in reversed(list(service.records))]}

    @app.get("/api/v1/jobs/{job_id}")
    async def get_job(job_id: str):
        service = tool_service()
        return guarded(lambda: service.describe(job_id, log=True))

    @app.post("/api/v1/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str):
        service = tool_service()
        return guarded(lambda: service.cancel(job_id))

    @app.get("/api/v1/jobs/{job_id}/files/{name}")
    async def job_file(job_id: str, name: str):
        service = tool_service()
        for path in guarded(lambda: service.artifacts(job_id)):
            if path.name == name:
                return FileResponse(path, filename=name)
        raise HTTPException(404, "Not found")

    @app.get("/api/v1/dataset")
    def dataset(path: str, split: str = "train"):
        tool_service()
        return guarded(lambda: tools.dataset_summary(space, path, split))

    @app.get("/api/v1/dataset/preview")
    def dataset_image(path: str, split: str = "train", index: int = 0):
        tool_service()
        return Response(guarded(lambda: tools.dataset_preview(space, path, split, index)), media_type="image/jpeg")

    def page():
        if not (STATIC / "index.html").is_file():
            raise HTTPException(503, "The Studio frontend is not built; see studio/frontend/README.md")
        return FileResponse(STATIC / "index.html", headers={"cache-control": "no-cache"})

    @app.get("/")
    def index():
        return page()

    @app.get("/assets/{name}")
    def asset(name: str):
        path = (STATIC / "assets" / name).resolve()
        if path.parent != (STATIC / "assets").resolve() or not path.is_file():
            raise HTTPException(404, "Not found")
        media = {".wasm": "application/wasm", ".mjs": "text/javascript", ".js": "text/javascript"}.get(path.suffix)
        # Hashed file names never change content, so browsers may keep them.
        return FileResponse(path, media_type=media, headers={"cache-control": "public, max-age=31536000, immutable"})

    @app.get("/{route}")
    def spa(route: str):
        if route not in ROUTES:
            raise HTTPException(404, "Not found")
        return page()

    return app


def serve(model_paths, host="127.0.0.1", port=8000, device="auto", log=print, workspace=None):
    try:
        import uvicorn
    except ImportError as exc:
        raise ConfigError('Studio needs: pip install "microdet[web]"') from exc
    local = host in LOOPBACK
    token = os.environ.get("MICRODET_API_TOKEN")
    app = create_app(model_paths, device, local=local, token=token, workspace=workspace)
    log(f"Workspace folder: {Path(workspace or Path.cwd()).resolve()}")
    if not model_paths:
        log("No --model given; load one from the Models page")
    log(f"MicroDet Studio: http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="warning")

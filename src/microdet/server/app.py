"""MicroDet Studio backend. Loopback by default; uploads are never written to disk."""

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


def create_app(model_paths=(), device="auto", *, local=True, token=None, requests_per_minute=120):
    try:
        from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
        from fastapi.responses import FileResponse, JSONResponse
        from PIL import Image
    except ImportError as exc:
        raise ConfigError('Studio needs: pip install "microdet[web]"') from exc

    import numpy as np

    from ..api import MicroDet
    from ..predictor import Predictor

    if not local and not token:
        raise ConfigError("Remote binding requires an API token in MICRODET_API_TOKEN")

    # Only models named at launch are reachable; clients never supply file paths.
    models = {}
    for path in model_paths:
        model = MicroDet(path)
        model_id, n = Path(path).stem, 1
        while model_id in models:
            n += 1
            model_id = f"{Path(path).stem}-{n}"
        backend = model.backend(device)
        models[model_id] = (model, Predictor(backend, model_id))

    app = FastAPI(title="MicroDet Studio", version=__version__, docs_url="/api/docs", redoc_url=None)
    slots = threading.BoundedSemaphore(2)
    inference_lock = threading.Lock()
    history = defaultdict(deque)

    def describe(model_id):
        model, predictor = models[model_id]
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
                "default-src 'self'; img-src 'self' blob: data:; object-src 'none'; frame-ancestors 'none'"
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

    def run(model_id, uploads, conf, iou, max_det):
        _, predictor = lookup(model_id)
        if not slots.acquire(blocking=False):
            raise HTTPException(429, "The server is busy; retry shortly")
        try:
            images = [decode(u) for u in uploads]
            with inference_lock:
                results = list(predictor.run(images, conf=conf, iou=iou, max_det=max_det))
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
    ):
        return run(model, [file], conf, iou, max_det)[0]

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

        _, predictor = lookup(model)
        if not slots.acquire(blocking=False):
            raise HTTPException(429, "The server is busy; retry shortly")
        try:
            with inference_lock:
                return benchmark(predictor.backend, warmup=5, runs=runs)
        finally:
            slots.release()

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/static/{name}")
    def static(name: str):
        if name not in ("app.js", "style.css"):
            raise HTTPException(404, "Not found")
        return FileResponse(STATIC / name)

    return app


def serve(model_paths, host="127.0.0.1", port=8000, device="auto", log=print):
    try:
        import uvicorn
    except ImportError as exc:
        raise ConfigError('Studio needs: pip install "microdet[web]"') from exc
    local = host in LOOPBACK
    app = create_app(model_paths, device, local=local, token=os.environ.get("MICRODET_API_TOKEN"))
    if not model_paths:
        log("warning: no --model given; Studio will start without a detector")
    log(f"MicroDet Studio: http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="warning")

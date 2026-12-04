"""Latency measurement on the current machine. Nothing here is estimated."""

import os
import platform
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch

from . import ops
from .errors import ConfigError


def benchmark(backend, model_path=None, imgsz=None, batch=1, warmup=10, runs=100, init_ms=None) -> dict:
    if runs < 1 or warmup < 0 or batch < 1:
        raise ConfigError("runs and batch must be positive and warmup non-negative")
    size = tuple(backend.input_size) if imgsz is None else (imgsz, imgsz)
    cfg = backend.cfg
    image = np.random.default_rng(0).integers(0, 256, (720, 1280, 3), np.uint8)
    cuda = backend.device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    times = {"preprocess": [], "forward": [], "postprocess": []}
    for i in range(warmup + runs):
        t0 = time.perf_counter()
        tensors = []
        for _ in range(batch):
            canvas, _ = ops.letterbox(image, size)
            tensors.append(ops.normalize(canvas, cfg.mean, cfg.std))
        x = torch.stack(tensors)
        if cuda:
            x = x.to(backend.device)
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        boxes, scores = backend(x)
        if cuda:
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        for b in range(batch):
            ops.postprocess(boxes[b], scores[b]).cpu()
        t3 = time.perf_counter()
        if i >= warmup:
            for key, value in zip(times, (t1 - t0, t2 - t1, t3 - t2)):
                times[key].append(value * 1000)
    total = np.sum([times[k] for k in times], axis=0)

    def summary(values):
        p50, p95, p99 = np.percentile(values, (50, 95, 99))
        return {"p50": round(float(p50), 3), "p95": round(float(p95), 3), "p99": round(float(p99), 3)}

    report = {
        "backend": backend.name,
        "device": str(backend.device),
        "precision": backend.precision,
        "input_shape": [batch, 3, *size],
        "warmup": warmup,
        "runs": runs,
        "latency_ms": {**{k: summary(v) for k, v in times.items()}, "end_to_end": summary(total)},
        "throughput_images_per_s": round(1000 * batch / float(np.median(total)), 2),
        "timing_boundaries": "synthetic 1280x720 input; excludes file decoding and drawing",
        "hardware": {
            "gpu": torch.cuda.get_device_name() if cuda else None,
            "cpu": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
        },
        "software": {"os": platform.platform(), "python": platform.python_version(), "torch": str(torch.__version__)},
        "date": date.today().isoformat(),
    }
    if init_ms is not None:
        report["model_init_ms"] = round(init_ms, 1)
    if cuda and backend.name == "pytorch":
        report["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    if hasattr(backend, "model"):
        report["parameters"] = sum(p.numel() for p in backend.model.parameters())
    if model_path:
        report["file_bytes"] = Path(model_path).stat().st_size
    return report

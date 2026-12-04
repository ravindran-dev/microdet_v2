"""Source handling and the shared preprocess -> forward -> postprocess pipeline."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import __version__, ops
from .data.dataset import read_image
from .data.tools import IMAGE_SUFFIXES
from .errors import ConfigError, MissingInputError
from .results import Results

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
STREAM_SCHEMES = ("rtsp://", "http://", "https://")


def source_kind(source) -> str:
    if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
        return "camera"
    if isinstance(source, str) and source.lower().startswith(STREAM_SCHEMES):
        return "stream"
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            return "directory"
        if not path.is_file():
            raise MissingInputError(f"Source not found: {path}")
        return "video" if path.suffix.lower() in VIDEO_SUFFIXES else "image"
    return "memory"


def _from_memory(item):
    """Convert one in-memory input to BGR uint8."""
    if isinstance(item, np.ndarray):
        if item.ndim != 3 or item.shape[2] != 3 or item.dtype != np.uint8:
            raise ConfigError("NumPy input must be an HxWx3 uint8 BGR array")
        return item
    if isinstance(item, torch.Tensor):
        if item.ndim != 3 or item.shape[0] != 3 or not item.is_floating_point() or item.min() < 0 or item.max() > 1:
            raise ConfigError("Tensor input must be 3xHxW (or Bx3xHxW) float RGB in [0, 1]")
        return (item.detach().cpu().permute(1, 2, 0).numpy()[:, :, ::-1] * 255).round().astype(np.uint8)
    if hasattr(item, "convert"):  # PIL image
        return np.asarray(item.convert("RGB"))[:, :, ::-1].copy()
    raise ConfigError(f"Unsupported source type: {type(item).__name__}")


def iter_frames(source, vid_stride=1, allow_stream=False):
    """Yield (label, BGR image, frame index or None, timestamp ms or None, decode ms)."""
    kind = source_kind(source)
    if kind in ("image", "directory"):
        if kind == "image":
            paths = [Path(source)]
        else:
            paths = sorted(p for p in Path(source).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
            if not paths:
                raise MissingInputError(f"No images in {source}")
        for path in paths:
            t = time.perf_counter()
            image = read_image(path)[:, :, ::-1].copy()
            yield str(path), image, None, None, (time.perf_counter() - t) * 1000
    elif kind == "memory":
        if isinstance(source, torch.Tensor) and source.ndim == 4:
            items = list(source)
        else:
            items = source if isinstance(source, (list, tuple)) else [source]
        for i, item in enumerate(items):
            if isinstance(item, (str, Path)):
                yield from iter_frames(item)
            else:
                yield f"memory:{i}", _from_memory(item), None, None, 0.0
    else:
        if kind == "stream" and not allow_stream:
            raise ConfigError("Network streams need explicit authorisation: pass allow_stream=True")
        if vid_stride < 1:
            raise ConfigError("vid_stride must be at least 1")
        capture = cv2.VideoCapture(int(source) if kind == "camera" else str(source))
        try:
            if not capture.isOpened():
                raise MissingInputError(f"Cannot open video source: {source}")
            index = 0
            while True:
                t = time.perf_counter()
                ok, image = capture.read()
                if not ok:
                    break
                if index % vid_stride == 0:
                    stamp = capture.get(cv2.CAP_PROP_POS_MSEC)
                    yield str(source), image, index, stamp, (time.perf_counter() - t) * 1000
                index += 1
            if index == 0:
                raise MissingInputError(f"No frames could be read from {source}")
        finally:
            capture.release()


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Predictor:
    def __init__(self, backend, model_id):
        self.backend = backend
        self.model_id = model_id

    def input_size(self, imgsz):
        if imgsz is None:
            return tuple(self.backend.input_size)
        size = (imgsz, imgsz) if isinstance(imgsz, int) else tuple(imgsz)
        if any(s <= 0 or s % 32 for s in size):
            raise ConfigError("imgsz must be a positive multiple of 32")
        if not self.backend.dynamic_size and size != tuple(self.backend.input_size):
            raise ConfigError(f"This exported model has a fixed input size {tuple(self.backend.input_size)}")
        return size

    def class_filter(self, classes):
        if classes is None:
            return None
        names = self.backend.names
        out = []
        for c in classes if isinstance(classes, (list, tuple)) else [classes]:
            if isinstance(c, str) and not c.isdigit():
                if c not in names:
                    raise ConfigError(f"Unknown class {c!r}; model classes: {', '.join(names)}")
                out.append(names.index(c))
            else:
                if not 0 <= int(c) < len(names):
                    raise ConfigError(f"Class id {c} is out of range")
                out.append(int(c))
        return out

    def run(
        self,
        source,
        *,
        conf=0.25,
        iou=0.45,
        imgsz=None,
        max_det=300,
        classes=None,
        agnostic_nms=False,
        min_box=0.0,
        batch=1,
        vid_stride=1,
        allow_stream=False,
    ):
        """Generator of Results; holds at most ``batch`` frames in memory."""
        values = conf if isinstance(conf, (list, tuple)) else [conf]
        if not all(0 <= v <= 1 for v in values) or not 0 <= iou <= 1:
            raise ConfigError("conf and iou must be between 0 and 1")
        if isinstance(conf, (list, tuple)) and len(conf) != len(self.backend.names):
            raise ConfigError("Per-class conf needs one value per class")
        if batch < 1 or max_det < 1:
            raise ConfigError("batch and max_det must be positive")
        size = self.input_size(imgsz)
        options = {
            "conf": conf,
            "iou": iou,
            "max_det": max_det,
            "classes": self.class_filter(classes),
            "agnostic": agnostic_nms,
            "min_box": min_box,
        }
        pending = []
        for frame in iter_frames(source, vid_stride, allow_stream):
            pending.append(frame)
            if len(pending) == batch:
                yield from self._infer(pending, size, options)
                pending = []
        if pending:
            yield from self._infer(pending, size, options)

    def _infer(self, frames, size, options):
        cfg = self.backend.cfg
        t0 = time.perf_counter()
        tensors, metas = [], []
        for _, image, *_ in frames:
            canvas, meta = ops.letterbox(image[:, :, ::-1], size)
            tensors.append(ops.normalize(canvas, cfg.mean, cfg.std))
            metas.append(meta)
        batch = torch.stack(tensors)
        t1 = time.perf_counter()
        boxes, scores = self.backend(batch)
        _sync(self.backend.device)
        t2 = time.perf_counter()
        outputs = []
        for b, meta in enumerate(metas):
            out = ops.postprocess(boxes[b], scores[b], **options).cpu()
            outputs.append((ops.boxes_to_original(out[:, :4], meta), out[:, 4], out[:, 5].long()))
        t3 = time.perf_counter()
        n = len(frames)
        info = {
            "model_id": self.model_id,
            "version": __version__,
            "backend": self.backend.name,
            "device": str(self.backend.device),
            "precision": self.backend.precision,
            "input_shape": list(size),
        }
        for (label, image, index, stamp, decode_ms), (xyxy, score, cls) in zip(frames, outputs):
            timing = {
                "decode": decode_ms,
                "preprocess": (t1 - t0) * 1000 / n,
                "forward": (t2 - t1) * 1000 / n,
                "postprocess": (t3 - t2) * 1000 / n,
            }
            yield Results(
                image,
                xyxy,
                score,
                cls,
                self.backend.names,
                timing,
                dict(info),
                label,
                index,
                stamp,
                list(self.backend.warnings),
            )

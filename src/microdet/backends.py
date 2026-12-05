"""Inference backends. Each maps a normalised NCHW batch to (boxes, probabilities)."""

import json
from pathlib import Path

import torch

from . import checkpoint
from .errors import ConfigError, MissingInputError, ValidationFailure
from .utils import select_device


class TorchBackend:
    name = "pytorch"

    def __init__(self, model, names, device="auto", half=False, warnings=()):
        self.device = select_device(device)
        if half and self.device.type != "cuda":
            raise ConfigError("half precision is only supported on CUDA")
        self.model = model.to(self.device).eval()
        self.half = half
        if half:
            self.model.half()
        self.names = list(names)
        self.cfg = model.cfg
        self.input_size = model.cfg.input_size
        self.dynamic_size = True
        self.precision = "fp16" if half else "fp32"
        self.warnings = list(warnings)

    @classmethod
    def load(cls, path, device="auto", half=False):
        model, names, data = checkpoint.load_model(path)
        notes = [checkpoint.LEGACY_WARNING] if model.cfg.distance_units == "pixel" else []
        return cls(model, names, device, half, notes)

    @torch.inference_mode()
    def __call__(self, batch):
        batch = batch.to(self.device)
        return self.model.decode(*self.model(batch.half() if self.half else batch))


class OnnxBackend:
    name = "onnxruntime"

    def __init__(self, path, device="auto", threads=0):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ConfigError('ONNX inference needs: pip install "microdet[onnx]"') from exc
        path = Path(path)
        if not path.is_file():
            raise MissingInputError(f"Model file not found: {path}")
        available = ort.get_available_providers()
        wanted = str(device)
        providers = ["CPUExecutionProvider"]
        if wanted.startswith("cuda") or wanted.isdigit():
            if "CUDAExecutionProvider" not in available:
                raise ConfigError("onnxruntime has no CUDA provider; install onnxruntime-gpu or use device=cpu")
            providers.insert(0, "CUDAExecutionProvider")
        elif wanted == "auto" and "CUDAExecutionProvider" in available:
            providers.insert(0, "CUDAExecutionProvider")
        elif wanted not in ("auto", "cpu"):
            raise ConfigError(f"Unsupported ONNX device {device!r}")
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        try:
            self.session = ort.InferenceSession(str(path), options, providers=providers)
        except Exception as exc:
            raise ValidationFailure(f"Cannot load ONNX model {path}: {exc}") from exc
        meta = self.session.get_modelmeta().custom_metadata_map
        if "microdet" not in meta:
            raise ValidationFailure(f"{path} lacks MicroDet metadata; export it with `microdet export`")
        info = json.loads(meta["microdet"])
        from .models import ModelConfig

        self.cfg = ModelConfig.from_dict(info["config"])
        self.names = info["names"]
        self.input_size = tuple(info["input_size"])
        self.dynamic_size = False
        self.precision = info.get("precision", "fp32")
        self.device = torch.device("cuda" if self.session.get_providers()[0].startswith("CUDA") else "cpu")
        self.warnings = []

    def __call__(self, batch):
        boxes, scores = self.session.run(None, {"images": batch.cpu().numpy()})
        return torch.from_numpy(boxes), torch.from_numpy(scores)


def load_backend(path, device="auto", half=False):
    if str(path).lower().endswith(".onnx"):
        if half:
            raise ConfigError("half precision is not supported for ONNX inference")
        return OnnxBackend(path, device)
    return TorchBackend.load(path, device, half)

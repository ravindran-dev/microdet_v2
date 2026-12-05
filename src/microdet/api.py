"""Public Python API."""

from __future__ import annotations

import time
from pathlib import Path

from . import checkpoint, registry
from .backends import OnnxBackend, TorchBackend
from .data.config import read_mapping
from .errors import ConfigError, MissingInputError
from .models import MODEL_CONFIGS, Detector, ModelConfig, build_model
from .predictor import Predictor, source_kind
from .utils import count_parameters

CONFIG_SUFFIXES = {".yaml", ".yml", ".toml"}


class MicroDet:
    """Load ``.pt``/``.ckpt``/``.onnx`` weights, a registry id, or an architecture name/config.

    ``MicroDet("microdet-n")`` or ``MicroDet("microdet-n.yaml")`` builds an untrained model.
    ``MicroDet("microdet-n.pt")`` loads a local file, falling back to the verified registry.
    """

    def __init__(self, source="microdet-n", names=None, offline=False):
        self.model: Detector | None = None
        self.onnx_path = None
        self.names = list(names) if names else None
        self.trained = False
        self._backend = None
        text = str(source)
        path = Path(text)
        suffix = path.suffix.lower()
        self.model_id = path.stem if suffix else text
        if suffix == ".onnx":
            if not path.is_file():
                raise MissingInputError(f"Model file not found: {path}")
            self.onnx_path = path
            self.trained = True
        elif suffix in CONFIG_SUFFIXES:
            self._from_config(path)
        elif suffix in (".pt", ".ckpt"):
            if not path.is_file():
                if path.name != text or path.stem not in registry.entries():
                    raise MissingInputError(f"Model file not found: {path}")
                path = registry.download(path.stem, offline=offline)
            self.path = path
            self.model, self.names, data = checkpoint.load_model(path)
            self.trained = True
            self.legacy = self.model.cfg.distance_units == "pixel"
        elif text in MODEL_CONFIGS:
            self._build(ModelConfig.from_dict(MODEL_CONFIGS[text].to_dict()))
        else:
            raise MissingInputError(f"Unknown model {text!r}; use a file path or one of {', '.join(MODEL_CONFIGS)}")

    def _from_config(self, path):
        if not path.is_file():
            if path.stem not in MODEL_CONFIGS:
                raise MissingInputError(f"Config file not found: {path}")
            return self._build(MODEL_CONFIGS[path.stem])
        raw = read_mapping(path)
        self.names = self.names or raw.pop("names", None)
        raw.pop("names", None)
        base = raw.pop("base", "microdet-n")
        if base not in MODEL_CONFIGS:
            raise ConfigError(f"Unknown base model {base!r}")
        self._build(ModelConfig.from_dict({**MODEL_CONFIGS[base].to_dict(), **raw}))

    def _build(self, cfg):
        count = len(self.names) if self.names else cfg.num_classes
        self.model = build_model(cfg, num_classes=count)
        self.names = self.names or [f"class{i}" for i in range(count)]

    def _require_torch(self):
        if self.model is None:
            raise ConfigError("This operation needs a PyTorch checkpoint, not an ONNX file")
        return self.model

    def backend(self, device="auto", half=False):
        key = (str(device), half)
        if self._backend is None or self._backend[0] != key:
            if self.onnx_path:
                backend = OnnxBackend(self.onnx_path, device)
                self.names = backend.names
            else:
                import copy

                notes = [checkpoint.LEGACY_WARNING] if self.model.cfg.distance_units == "pixel" else []
                if not self.trained:
                    notes.append("This model is untrained; its detections are meaningless.")
                model = copy.deepcopy(self.model) if half else self.model
                backend = TorchBackend(model, self.names, device, half, notes)
            self._backend = (key, backend)
        return self._backend[1]

    def predict(self, source, *, device="auto", half=False, stream=False, **options):
        """Return a list of Results, or a generator with ``stream=True`` (required for live/video)."""
        predictor = Predictor(self.backend(device, half), self.model_id)
        if not stream and source_kind(source) in ("video", "camera", "stream"):
            raise ConfigError("Video and camera sources need stream=True so frames are not all held in memory")
        results = predictor.run(source, **options)
        return results if stream else list(results)

    __call__ = predict

    def train(self, data, log=print, **options):
        from .engine.trainer import train

        self._require_torch()
        options = {"output": f"runs/{self.model_id}", **options}
        if self.trained:
            options.setdefault("weights", str(self.path))
        else:
            if self.model_id not in MODEL_CONFIGS:
                raise ConfigError("Training from scratch supports the built-in architectures only")
            options.setdefault("model", self.model_id)
        summary = train({"data": str(data), **options}, log=log)
        best = Path(summary["output"]) / "weights" / "best.pt"
        if best.is_file():
            self.__init__(str(best))
        return summary

    def val(self, data, split="val", device="auto", **options):
        from .data import load_data_config
        from .engine.validator import validate
        from .utils import select_device

        config = load_data_config(data)
        if self.onnx_path:  # exported model: evaluate the ONNX Runtime outputs themselves
            backend = self.backend(device)
            if len(config.names) != len(backend.names):
                raise ConfigError(f"Model has {len(backend.names)} classes; dataset has {len(config.names)}")
            return validate(backend, config, split, **options)
        model = self._require_torch()
        if len(config.names) != len(self.names):
            raise ConfigError(f"Model has {len(self.names)} classes; dataset has {len(config.names)}")
        self._backend = None
        return validate(model.to(select_device(device)), config, split, **options)

    def export(self, format="onnx", output=None, **options):
        from .export import export_onnx

        model = self._require_torch()
        self._backend = None
        if format != "onnx":
            raise ConfigError("Only format=onnx is implemented")
        return export_onnx(model, self.names, output or f"{self.model_id}.onnx", **options)

    def benchmark(self, device="auto", half=False, **options):
        from .benchmark import benchmark

        self._backend = None
        t = time.perf_counter()
        backend = self.backend(device, half)
        path = self.onnx_path or getattr(self, "path", None)
        return benchmark(backend, path, init_ms=(time.perf_counter() - t) * 1000, **options)

    def info(self):
        if self.model is None:
            backend = self.backend("cpu")
            return {
                "model_id": self.model_id,
                "format": "onnx",
                "names": self.names,
                "config": backend.cfg.to_dict(),
                "file_bytes": self.onnx_path.stat().st_size,
            }
        params = count_parameters(self.model)
        return {
            "model_id": self.model_id,
            "trained": self.trained,
            "parameters": params,
            "fp32_megabytes": round(params * 4 / 1e6, 2),
            "names": self.names,
            "config": self.model.cfg.to_dict(),
        }

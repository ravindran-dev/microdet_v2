"""ONNX export with an embedded manifest and a numerical parity check."""

import json
import logging
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import __version__, ops
from .data.tools import sha256
from .errors import ConfigError, ValidationFailure

BOX_TOLERANCE_PX = 0.05
SCORE_TOLERANCE = 1e-3


class _Decoded(nn.Module):
    """Network plus box decoding (NMS stays in the runtime)."""

    def __init__(self, model, size):
        super().__init__()
        self.model = model
        shapes = [(size[0] // s, size[1] // s) for s in model.cfg.strides]
        points, strides = ops.make_points(shapes, model.cfg.strides)
        if model.cfg.distance_units != "stride":
            strides = torch.ones_like(strides)
        self.register_buffer("points", points)
        self.register_buffer("scale", strides[:, None])

    def forward(self, images):
        cls, reg, _ = self.model(images)
        distances = ops.dfl_expectation(reg) * self.scale
        return ops.distance2box(self.points, distances), cls.sigmoid()


def export_onnx(model, names, output, imgsz=None, dynamic_batch=True, opset=18) -> dict:
    try:
        import onnx
        import onnxruntime as ort
    except ImportError as exc:
        raise ConfigError('ONNX export needs: pip install "microdet[onnx]"') from exc
    size = tuple(model.cfg.input_size) if imgsz is None else (imgsz, imgsz)
    if any(s <= 0 or s % 32 for s in size):
        raise ConfigError("imgsz must be a positive multiple of 32")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu().float().eval()
    wrapper = _Decoded(model, size).eval()
    example = torch.zeros(2, 3, *size)
    logging.getLogger("torch.onnx").setLevel(logging.ERROR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            wrapper,
            (example,),
            str(output),
            input_names=["images"],
            output_names=["boxes", "scores"],
            opset_version=opset,
            dynamo=True,
            external_data=False,
            verbose=False,
            dynamic_shapes=({0: torch.export.Dim("batch")},) if dynamic_batch else None,
        )
    graph = onnx.load(str(output))
    info = {"config": model.cfg.to_dict(), "names": list(names), "input_size": list(size), "microdet": __version__}
    entry = graph.metadata_props.add()
    entry.key, entry.value = "microdet", json.dumps(info)
    onnx.checker.check_model(graph)
    onnx.save(graph, str(output))

    batch = 2 if dynamic_batch else example.shape[0]
    probe = torch.from_numpy(np.random.default_rng(0).normal(0, 1, (batch, 3, *size)).astype(np.float32))
    with torch.inference_mode():
        reference = wrapper(probe)
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    results = session.run(None, {"images": probe.numpy()})
    errors = [float(np.abs(r.numpy() - o).max()) for r, o in zip(reference, results)]
    passed = errors[0] <= BOX_TOLERANCE_PX and errors[1] <= SCORE_TOLERANCE
    manifest = {
        **info,
        "format": "onnx",
        "opset": opset,
        "precision": "fp32",
        "dynamic_batch": dynamic_batch,
        "outputs": {"boxes": "[B, P, 4] xyxy in input pixels", "scores": "[B, P, C] probabilities"},
        "preprocessing": "RGB, letterbox (pad 114), /255, then (x - mean) / std",
        "file": output.name,
        "bytes": output.stat().st_size,
        "sha256": sha256(output),
        "parity": {
            "max_box_error_px": errors[0],
            "max_score_error": errors[1],
            "passed": passed,
            "reference": "PyTorch FP32 CPU, random input",
        },
    }
    output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    if not passed:
        raise ValidationFailure(f"ONNX parity check failed: box {errors[0]:.4g}px, score {errors[1]:.4g}")
    return manifest

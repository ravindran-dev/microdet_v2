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


PRECISIONS = ("fp32", "fp16", "int8")
FP16_BOX_TOLERANCE_PX, FP16_SCORE_TOLERANCE = 2.0, 0.02


def _set_metadata(path, info):
    import onnx

    graph = onnx.load(str(path))
    for entry in list(graph.metadata_props):
        if entry.key == "microdet":
            graph.metadata_props.remove(entry)
    entry = graph.metadata_props.add()
    entry.key, entry.value = "microdet", json.dumps(info)
    onnx.checker.check_model(graph)
    onnx.save(graph, str(path))


def _calibration_batches(data, size, mean, std, count):
    """Representative inputs for INT8 calibration, from the TRAIN split only (never val/test)."""
    import cv2

    from .data import load_data_config
    from .data.config import read_coco

    entry = load_data_config(data).split("train")
    images = sorted(read_coco(entry.annotations)["images"], key=lambda im: im["file_name"])
    if not images:
        raise ConfigError("The dataset's train split has no images for calibration")
    step = max(1, len(images) // count)
    for im in images[::step][:count]:
        image = cv2.imread(str(Path(entry.images) / im["file_name"]))
        if image is None:
            continue
        canvas, _ = ops.letterbox(image[:, :, ::-1], size)
        yield ops.normalize(canvas, mean, std)[None].numpy()


def _topological(graph):
    """Reorder nodes so each one follows its inputs (the float16 converter appends its input casts last)."""
    ready = {i.name for i in graph.input} | {i.name for i in graph.initializer} | {""}
    nodes, ordered = list(graph.node), []
    while nodes:
        rest = [n for n in nodes if not all(i in ready for i in n.input)]
        done = [n for n in nodes if all(i in ready for i in n.input)]
        if not done:
            raise ValidationFailure("The converted graph has a cycle or an undefined input")
        for n in done:
            ordered.append(n)
            ready.update(n.output)
        nodes = rest
    del graph.node[:]
    graph.node.extend(ordered)


def _reduce(src, dst, precision, data, size, cfg, calib_images):
    import onnx

    if precision == "fp16":
        from onnxruntime.transformers.float16 import convert_float_to_float16

        # Inputs and outputs stay float32, so every runtime (and the browser) uses the model unchanged.
        converted = convert_float_to_float16(onnx.load(str(src)), keep_io_types=True)
        _topological(converted.graph)
        onnx.save(converted, str(dst))
        return {"method": "float16 weights and activations; float32 inputs/outputs"}
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    batches = list(_calibration_batches(data, size, cfg.mean, cfg.std, calib_images))

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.items = iter({"images": b} for b in batches)

        def get_next(self):
            return next(self.items, None)

    # Only convolutions are quantised: box decoding (DFL softmax, distances in pixels) stays float,
    # because 8-bit box coordinates would cost several pixels of localisation.
    quantize_static(
        str(src),
        str(dst),
        Reader(),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        op_types_to_quantize=["Conv"],
    )
    return {
        "method": "static QDQ, per-channel int8 weights, uint8 activations, convolutions only",
        "calibration": f"{len(batches)} images from the train split of {data}",
    }


def _accuracy(paths, data, log):
    from .api import MicroDet

    out = {}
    for name, path in paths.items():
        if log:
            log(f"Measuring {name} accuracy on the val split...")
        metrics = MicroDet(str(path)).val(data, split="val", device="cpu")
        out[name] = {"mAP50_95": metrics["mAP50_95"], "mAP50": metrics["mAP50"]}
    return out


def export_onnx(
    model,
    names,
    output,
    imgsz=None,
    dynamic_batch=True,
    opset=18,
    precision="fp32",
    data=None,
    calib_images=100,
    max_drop=0.02,
    log=None,
) -> dict:
    """Export to ONNX. fp16/int8 are derived from the fp32 graph and checked for accuracy against it.

    ``data`` (dataset.yaml) is required for int8 (calibration on train, accuracy on val) and optional for
    fp16. If mAP50-95 drops by more than ``max_drop`` the reduced model is removed and export fails.
    """
    if precision not in PRECISIONS:
        raise ConfigError(f"precision must be one of {', '.join(PRECISIONS)}")
    if precision == "int8" and not data:
        raise ConfigError(
            "INT8 export needs data=<dataset.yaml>: calibration uses its train split and accuracy is checked on val"
        )
    try:
        import onnx  # noqa: F401  (needed by the exporter; fail early with an install hint)
        import onnxruntime as ort
    except ImportError as exc:
        raise ConfigError('ONNX export needs: pip install "microdet[onnx]"') from exc
    size = tuple(model.cfg.input_size) if imgsz is None else (imgsz, imgsz)
    if any(s <= 0 or s % 32 for s in size):
        raise ConfigError("imgsz must be a positive multiple of 32")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    final = output
    if precision != "fp32":
        output = final.with_name(final.stem + ".fp32-reference.onnx")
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
    info = {"config": model.cfg.to_dict(), "names": list(names), "input_size": list(size), "microdet": __version__}
    _set_metadata(output, {**info, "precision": "fp32"})

    batch = 2 if dynamic_batch else example.shape[0]
    probe = torch.from_numpy(np.random.default_rng(0).normal(0, 1, (batch, 3, *size)).astype(np.float32))
    with torch.inference_mode():
        reference = wrapper(probe)

    def parity(path):
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        results = session.run(None, {"images": probe.numpy()})
        return [float(np.abs(r.numpy() - o).max()) for r, o in zip(reference, results)]

    errors = parity(output)
    if errors[0] > BOX_TOLERANCE_PX or errors[1] > SCORE_TOLERANCE:
        output.unlink(missing_ok=True)
        raise ValidationFailure(f"ONNX parity check failed: box {errors[0]:.4g}px, score {errors[1]:.4g}")
    check = {"max_box_error_px": errors[0], "max_score_error": errors[1], "passed": True}
    reduction, accuracy = None, None
    ok = False
    try:
        if precision != "fp32":
            reduction = _reduce(output, final, precision, data, size, model.cfg, calib_images)
            _set_metadata(final, {**info, "precision": precision})
            errors = parity(final)
            check = {"max_box_error_px": errors[0], "max_score_error": errors[1]}
            if precision == "fp16":
                check["passed"] = errors[0] <= FP16_BOX_TOLERANCE_PX and errors[1] <= FP16_SCORE_TOLERANCE
                check["tolerance"] = {"box_px": FP16_BOX_TOLERANCE_PX, "score": FP16_SCORE_TOLERANCE}
            else:
                check["passed"] = None
                check["note"] = "random input lies outside the calibration range; judged by dataset accuracy instead"
            if data:
                accuracy = _accuracy({"fp32": output, precision: final}, data, log)
                ref, got = accuracy["fp32"]["mAP50_95"], accuracy[precision]["mAP50_95"]
                accuracy["mAP50_95_drop"] = None if ref is None or got is None else ref - got
                accuracy["max_drop"] = max_drop
                accuracy["split"] = "val"
                accuracy["passed"] = accuracy["mAP50_95_drop"] is not None and accuracy["mAP50_95_drop"] <= max_drop
        ok = True
    finally:
        if not ok and final != output:
            final.unlink(missing_ok=True)  # never leave a half-made reduced model behind
        if final != output:
            output.unlink(missing_ok=True)  # the fp32 reference was only needed for the checks
    manifest = {
        **info,
        "format": "onnx",
        "opset": opset,
        "precision": precision,
        "dynamic_batch": dynamic_batch,
        "outputs": {"boxes": "[B, P, 4] xyxy in input pixels", "scores": "[B, P, C] probabilities"},
        "preprocessing": "RGB, letterbox (pad 114), /255, then (x - mean) / std",
        "file": final.name,
        "bytes": final.stat().st_size,
        "sha256": sha256(final),
        "parity": {**check, "reference": "PyTorch FP32 CPU, random input"},
    }
    if reduction:
        manifest["reduction"] = reduction
    if accuracy:
        manifest["accuracy"] = accuracy
    rejected = check["passed"] is False or (accuracy is not None and not accuracy["passed"])
    if rejected:
        final.unlink(missing_ok=True)
        manifest["rejected"] = True
        manifest["bytes"] = manifest["sha256"] = None
    final.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    if rejected:
        if accuracy is not None and not accuracy["passed"]:
            raise ValidationFailure(
                f"{precision} model rejected: mAP50-95 dropped by {accuracy['mAP50_95_drop']} (limit {max_drop}); "
                f"details in {final.with_suffix('.json')}"
            )
        raise ValidationFailure(f"{precision} parity check failed: box {errors[0]:.4g}px, score {errors[1]:.4g}")
    return manifest

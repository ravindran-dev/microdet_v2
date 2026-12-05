"""Safe weight serialisation and strict loading.

Everything is read with ``weights_only=True`` and loaded with ``strict=True``.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import replace
from pathlib import Path

import torch

from .errors import MissingInputError, ValidationFailure
from .models import Detector, ModelConfig

FORMAT = "microdet"
FORMAT_VERSION = 2


def read(path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise MissingInputError(f"Model file not found: {path}")
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # torch raises many types for damaged or unsafe files
        raise ValidationFailure(
            f"Cannot safely load {path}: it is corrupt or contains non-tensor objects. ({type(exc).__name__})"
        ) from exc
    if not isinstance(data, dict):
        raise ValidationFailure(f"{path} is not a MicroDet checkpoint")
    return data


def _umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


def atomic_save(data: dict, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        torch.save(data, tmp)
        os.chmod(tmp, 0o666 & ~_umask())  # mkstemp creates 0600
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def pack(model: Detector, names, **extra) -> dict:
    return {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "config": model.cfg.to_dict(),
        "names": list(names),
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        **extra,
    }


def is_legacy(data: dict) -> bool:
    return "format" not in data and any(k.startswith("layers.") for k in data.get("model", {}))


_LEGACY_PREFIX = {"layers.0.module.": "backbone.", "layers.1.module.": "neck.", "layers.2.module.": "head."}


def convert_legacy(data: dict, names=("person",)) -> dict:
    """Rename a MicroDet 0.1 checkpoint to the V2 layout without changing its behaviour."""
    state = {}
    for key, value in data["model"].items():
        for old, new in _LEGACY_PREFIX.items():
            if key.startswith(old):
                state[new + key[len(old) :]] = value
                break
        else:
            raise ValidationFailure(f"Unrecognised legacy parameter: {key}")
    num_classes = state["head.cls_heads.0.weight"].shape[0]
    if len(names) != num_classes:
        raise ValidationFailure(f"Checkpoint has {num_classes} classes but {len(names)} names were given")
    cfg = replace(
        ModelConfig(),
        name="microdet-legacy",
        num_classes=num_classes,
        reg_max=state["head.reg_heads.0.weight"].shape[0] // 4 - 1,
        distance_units="pixel",
    )
    return {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "config": cfg.to_dict(),
        "names": list(names),
        "model": state,
        "legacy": {"epoch": data.get("epoch"), "best_metric": data.get("best_metric")},
    }


LEGACY_WARNING = (
    "This is a MicroDet 0.1 checkpoint. It was trained with pixel-unit box regression that caps boxes at "
    "2 * reg_max pixels (14 px); its detections are not usable. Retrain with MicroDet V2."
)


def load_model(path, device="cpu"):
    """Return (model in eval mode, class names, checkpoint dict)."""
    data = read(path)
    if is_legacy(data):
        data = convert_legacy(data)
    if data.get("format") != FORMAT:
        raise ValidationFailure(f"{path} is not a MicroDet checkpoint")
    if data.get("format_version") != FORMAT_VERSION:
        raise ValidationFailure(f"Unsupported checkpoint format version {data.get('format_version')}")
    model = Detector(ModelConfig.from_dict(data["config"]))
    try:
        model.load_state_dict(data["model"], strict=True)
    except RuntimeError as exc:
        raise ValidationFailure(f"Weights in {path} do not match the declared architecture: {exc}") from exc
    names = list(data["names"])
    if len(names) != model.cfg.num_classes:
        raise ValidationFailure(f"{path}: {len(names)} class names for {model.cfg.num_classes} classes")
    return model.to(device).eval(), names, data

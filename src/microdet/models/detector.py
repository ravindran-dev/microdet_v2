from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace

import torch
from torch import nn

from .. import ops
from ..errors import ConfigError
from .backbone import ShuffleNetV2
from .head import MicroDetHead
from .neck import GhostPAN

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class ModelConfig:
    name: str = "microdet-n"
    backbone: str = "1.0x"
    neck_channels: int = 96
    head_channels: int = 96
    head_convs: int = 2
    kernel_size: int = 5
    strides: tuple = (8, 16, 32)
    reg_max: int = 16
    act: str = "leakyrelu"
    num_classes: int = 1
    input_size: tuple = (640, 640)
    # "stride": distances are multiplied by the level stride (correct).
    # "pixel": only for migrated legacy checkpoints, which regressed raw pixels.
    distance_units: str = "stride"
    mean: tuple = field(default=IMAGENET_MEAN)
    std: tuple = field(default=IMAGENET_STD)

    def to_dict(self):
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: dict) -> ModelConfig:
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ConfigError(f"Unknown model config keys: {', '.join(unknown)}")
        cfg = cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in data.items()})
        cfg.validate()
        return cfg

    def validate(self):
        if self.num_classes < 1:
            raise ConfigError("num_classes must be at least 1")
        if self.reg_max < 1:
            raise ConfigError("reg_max must be at least 1")
        if tuple(self.strides) != (8, 16, 32):
            raise ConfigError("Only strides (8, 16, 32) are supported by this backbone")
        if len(self.input_size) != 2 or any(s <= 0 or s % 32 for s in self.input_size):
            raise ConfigError("input_size must be two positive multiples of 32")
        if self.distance_units not in ("stride", "pixel"):
            raise ConfigError("distance_units must be 'stride' or 'pixel'")


MODEL_CONFIGS = {
    "microdet-n": ModelConfig("microdet-n"),
    "microdet-t": ModelConfig("microdet-t", neck_channels=160, head_channels=160),
    "microdet-s": ModelConfig("microdet-s", backbone="1.5x", neck_channels=192, head_channels=192),
    "microdet-m": ModelConfig("microdet-m", backbone="2.0x", neck_channels=256, head_channels=256, head_convs=3),
}


class Detector(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.backbone = ShuffleNetV2(cfg.backbone, cfg.act)
        self.neck = GhostPAN(self.backbone.out_channels, cfg.neck_channels, cfg.kernel_size, cfg.act)
        self.head = MicroDetHead(
            cfg.num_classes,
            cfg.neck_channels,
            cfg.head_channels,
            cfg.head_convs,
            cfg.kernel_size,
            cfg.strides,
            cfg.reg_max,
            cfg.act,
        )

    def forward(self, x):
        """Return (cls logits [B, P, C], reg logits [B, P, 4*(reg_max+1)], level shapes)."""
        levels = self.head(self.neck(self.backbone(x)))
        cls = torch.cat([c.flatten(2) for c, _ in levels], 2).transpose(1, 2).contiguous()
        reg = torch.cat([r.flatten(2) for _, r in levels], 2).transpose(1, 2).contiguous()
        return cls, reg, [c.shape[-2:] for c, _ in levels]

    def decode(self, cls, reg, shapes):
        """Raw outputs -> (boxes [B, P, 4] in input pixels, class probabilities [B, P, C])."""
        points, strides = ops.make_points(shapes, self.cfg.strides, cls.device)
        distances = ops.dfl_expectation(reg.float())
        if self.cfg.distance_units == "stride":
            distances = distances * strides[:, None]
        return ops.distance2box(points, distances), cls.float().sigmoid()


def build_model(name_or_cfg="microdet-n", **overrides) -> Detector:
    if isinstance(name_or_cfg, ModelConfig):
        cfg = name_or_cfg
    else:
        if name_or_cfg not in MODEL_CONFIGS:
            raise ConfigError(f"Unknown model {name_or_cfg!r}; available: {', '.join(MODEL_CONFIGS)}")
        cfg = MODEL_CONFIGS[name_or_cfg]
    return Detector(replace(cfg, **overrides) if overrides else cfg)

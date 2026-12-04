"""ShuffleNetV2 backbone, layout-compatible with legacy MicroDet checkpoints."""

import re

import torch
from torch import nn

from .blocks import ConvBNAct, activation, channel_shuffle

WIDTHS = {"0.5x": (48, 96, 192), "1.0x": (116, 232, 464), "1.5x": (176, 352, 704), "2.0x": (244, 488, 976)}
STEM_CHANNELS = 24
REPEATS = (4, 8, 4)


class ShuffleUnit(nn.Module):
    def __init__(self, c_in, c_out, stride, act):
        super().__init__()
        self.stride = stride
        half = c_out // 2
        if stride == 1:
            self.branch1 = None
            c_branch = c_in // 2
        else:
            self.branch1 = nn.Sequential(
                ConvBNAct(c_in, c_in, 3, 2, groups=c_in, act="none"), ConvBNAct(c_in, half, act=act)
            )
            c_branch = c_in
        self.branch2 = nn.Sequential(
            ConvBNAct(c_branch, half, act=act),
            ConvBNAct(half, half, 3, stride, groups=half, act="none"),
            ConvBNAct(half, half, act=act),
        )

    def forward(self, x):
        if self.stride == 1:
            a, b = x.chunk(2, 1)
            return channel_shuffle(torch.cat((a, self.branch2(b)), 1))
        return channel_shuffle(torch.cat((self.branch1(x), self.branch2(x)), 1))


class ShuffleNetV2(nn.Module):
    def __init__(self, width="1.0x", act="leakyrelu"):
        super().__init__()
        if width not in WIDTHS:
            raise ValueError(f"Unknown backbone width {width!r}; choose from {sorted(WIDTHS)}")
        self.width = width
        self.out_channels = WIDTHS[width]
        self.stem = nn.Sequential(
            nn.Conv2d(3, STEM_CHANNELS, 3, 2, 1, bias=False),
            nn.BatchNorm2d(STEM_CHANNELS),
            activation(act),
            nn.MaxPool2d(3, 2, 1),
        )
        c_in = STEM_CHANNELS
        for name, c_out, repeat in zip(("stage2", "stage3", "stage4"), self.out_channels, REPEATS):
            units = [ShuffleUnit(c_in, c_out, 2, act)]
            units += [ShuffleUnit(c_out, c_out, 1, act) for _ in range(repeat - 1)]
            setattr(self, name, nn.Sequential(*units))
            c_in = c_out
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        c3 = self.stage2(self.stem(x))
        c4 = self.stage3(c3)
        return c3, c4, self.stage4(c4)


_TV_BRANCH = {
    "branch1": {"0": "0.conv", "1": "0.bn", "2": "1.conv", "3": "1.bn"},
    "branch2": {"0": "0.conv", "1": "0.bn", "3": "1.conv", "4": "1.bn", "5": "2.conv", "6": "2.bn"},
}


def remap_torchvision_key(key: str):
    """Translate a torchvision ShuffleNetV2 parameter name; None if unused here."""
    if key.startswith("conv1."):
        return "stem." + key[len("conv1.") :]
    m = re.match(r"(stage\d\.\d+)\.(branch[12])\.(\d)\.(.+)", key)
    if m:
        unit, branch, index, leaf = m.groups()
        return f"{unit}.{branch}.{_TV_BRANCH[branch][index]}.{leaf}"
    return None


def load_imagenet_weights(backbone: ShuffleNetV2, state_dict=None) -> int:
    """Load torchvision ImageNet weights; raise unless every backbone tensor is filled."""
    if state_dict is None:
        from torchvision import models

        factory = {
            "0.5x": (models.shufflenet_v2_x0_5, models.ShuffleNet_V2_X0_5_Weights),
            "1.0x": (models.shufflenet_v2_x1_0, models.ShuffleNet_V2_X1_0_Weights),
            "1.5x": (models.shufflenet_v2_x1_5, models.ShuffleNet_V2_X1_5_Weights),
            "2.0x": (models.shufflenet_v2_x2_0, models.ShuffleNet_V2_X2_0_Weights),
        }[backbone.width]
        state_dict = factory[1].IMAGENET1K_V1.get_state_dict(progress=False)
    mapped = {remap_torchvision_key(k): v for k, v in state_dict.items()}
    mapped.pop(None, None)
    own = backbone.state_dict()
    # Older torchvision weights lack num_batches_tracked.
    for k, v in own.items():
        if k.endswith("num_batches_tracked"):
            mapped.setdefault(k, v)
    backbone.load_state_dict(mapped, strict=True)
    return len(mapped)

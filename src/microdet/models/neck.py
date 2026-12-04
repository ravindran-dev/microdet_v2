"""GhostPAN feature aggregation (the legacy MicroDet neck)."""

import torch
from torch import nn

from .blocks import ConvBNAct, DepthwiseSeparable


class FusionBlock(nn.Module):
    def __init__(self, c_in, c_out, k, act):
        super().__init__()
        self.blocks = nn.Sequential(
            nn.Sequential(
                ConvBNAct(c_in, c_out, act=act),
                DepthwiseSeparable(c_out, c_out, k, act=act),
                ConvBNAct(c_out, c_out, act=act),
            )
        )

    def forward(self, x):
        return self.blocks(x)


class GhostPAN(nn.Module):
    def __init__(self, in_channels, out_channels=96, kernel_size=5, act="leakyrelu"):
        super().__init__()
        self.in_channels = list(in_channels)
        pairs = len(self.in_channels) - 1
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.reduce_layers = nn.ModuleList(ConvBNAct(c, out_channels, act=act) for c in self.in_channels)
        self.top_down_blocks = nn.ModuleList(
            FusionBlock(out_channels * 2, out_channels, kernel_size, act) for _ in range(pairs)
        )
        self.downsamples = nn.ModuleList(
            ConvBNAct(out_channels, out_channels, kernel_size, 2, act=act) for _ in range(pairs)
        )
        self.bottom_up_blocks = nn.ModuleList(
            FusionBlock(out_channels * 2, out_channels, kernel_size, act) for _ in range(pairs)
        )

    def forward(self, feats):
        if len(feats) != len(self.in_channels):
            raise ValueError(f"GhostPAN expected {len(self.in_channels)} feature maps, got {len(feats)}")
        feats = [reduce(f) for reduce, f in zip(self.reduce_layers, feats)]
        inner = [feats[-1]]
        for step, level in enumerate(range(len(feats) - 2, -1, -1)):
            merged = torch.cat((self.upsample(inner[0]), feats[level]), 1)
            inner.insert(0, self.top_down_blocks[step](merged))
        outs = [inner[0]]
        for i, down in enumerate(self.downsamples):
            outs.append(self.bottom_up_blocks[i](torch.cat((down(outs[-1]), inner[i + 1]), 1)))
        return outs

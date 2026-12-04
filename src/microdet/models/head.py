"""Anchor-free detection head with distributional box regression."""

import math

from torch import nn

from .blocks import DepthwiseSeparable


class MicroDetHead(nn.Module):
    def __init__(
        self,
        num_classes,
        in_channels=96,
        feat_channels=96,
        stacked_convs=2,
        kernel_size=5,
        strides=(8, 16, 32),
        reg_max=16,
        act="leakyrelu",
    ):
        super().__init__()
        self.num_classes = num_classes
        self.reg_max = reg_max
        self.strides = tuple(strides)
        self.stems = nn.ModuleList()
        self.cls_heads = nn.ModuleList()
        self.reg_heads = nn.ModuleList()
        for _ in self.strides:
            self.stems.append(
                nn.Sequential(
                    *(
                        DepthwiseSeparable(
                            in_channels if i == 0 else feat_channels, feat_channels, kernel_size, act=act
                        )
                        for i in range(stacked_convs)
                    )
                )
            )
            self.cls_heads.append(nn.Conv2d(feat_channels, num_classes, 1))
            self.reg_heads.append(nn.Conv2d(feat_channels, 4 * (reg_max + 1), 1))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Start with ~1% foreground probability so background does not dominate early training.
        for conv in self.cls_heads:
            nn.init.constant_(conv.bias, -math.log((1 - 0.01) / 0.01))

    def forward(self, feats):
        outs = []
        for feat, stem, cls_head, reg_head in zip(feats, self.stems, self.cls_heads, self.reg_heads):
            x = stem(feat)
            outs.append((cls_head(x), reg_head(x)))
        return outs

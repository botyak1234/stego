from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from steganogan.models.blocks import ConvBlock


class StegaDiscriminator(nn.Module):
    def __init__(self, image_channels: int = 3, base_channels: int = 64) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(
                image_channels,
                base_channels,
                stride=2,
                norm=False,
                activation="lrelu",
                spectral=True,
            ),
            ConvBlock(
                base_channels,
                base_channels * 2,
                stride=2,
                norm=False,
                activation="lrelu",
                spectral=True,
            ),
            ConvBlock(
                base_channels * 2,
                base_channels * 4,
                stride=2,
                norm=False,
                activation="lrelu",
                spectral=True,
            ),
            ConvBlock(
                base_channels * 4,
                base_channels * 8,
                stride=2,
                norm=False,
                activation="lrelu",
                spectral=True,
            ),
        )
        self.head = nn.utils.spectral_norm(
            nn.Conv2d(base_channels * 8, 1, kernel_size=3, stride=1, padding=1)
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        patch_logits = self.head(self.features(image))
        return F.adaptive_avg_pool2d(patch_logits, output_size=1).flatten(1)


from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from steganogan.models.blocks import ConvBlock, ResidualBlock


class StegaDecoder(nn.Module):
    def __init__(
        self,
        message_bits: int,
        image_channels: int = 3,
        hidden_channels: int = 64,
        num_residual_blocks: int = 4,
    ) -> None:
        super().__init__()
        self.message_bits = message_bits

        self.stem = ConvBlock(
            image_channels,
            hidden_channels,
            norm=True,
            activation="gelu",
        )
        body_blocks = [ResidualBlock(hidden_channels, activation="gelu") for _ in range(num_residual_blocks)]
        self.body = nn.Sequential(*body_blocks)
        self.downsample = nn.Sequential(
            ConvBlock(hidden_channels, hidden_channels * 2, stride=2, norm=True, activation="gelu"),
            ConvBlock(hidden_channels * 2, hidden_channels * 2, norm=True, activation="gelu"),
            ConvBlock(hidden_channels * 2, hidden_channels * 4, stride=2, norm=True, activation="gelu"),
            ConvBlock(hidden_channels * 4, hidden_channels * 4, norm=True, activation="gelu"),
        )
        self.head = nn.Conv2d(hidden_channels * 4, message_bits, kernel_size=1, stride=1, padding=0)

    def forward(self, stego: torch.Tensor) -> torch.Tensor:
        x = self.stem(stego)
        x = self.body(x)
        x = self.downsample(x)
        x = self.head(x)
        return F.adaptive_avg_pool2d(x, output_size=1).flatten(1)


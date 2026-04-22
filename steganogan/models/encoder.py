from __future__ import annotations

import torch
import torch.nn as nn

from steganogan.models.blocks import ConvBlock, ResidualBlock


class StegaEncoder(nn.Module):
    def __init__(
        self,
        message_bits: int,
        image_channels: int = 3,
        hidden_channels: int = 64,
        num_residual_blocks: int = 4,
        residual_factor: float = 0.1,
    ) -> None:
        super().__init__()
        self.message_bits = message_bits
        self.residual_factor = residual_factor

        self.image_stem = ConvBlock(
            image_channels,
            hidden_channels,
            norm=True,
            activation="gelu",
        )
        self.message_projection = nn.Sequential(
            nn.Conv2d(message_bits, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1),
            nn.GELU(),
        )
        self.fusion = ConvBlock(
            hidden_channels * 2,
            hidden_channels,
            norm=True,
            activation="gelu",
        )
        self.body = nn.Sequential(
            *[ResidualBlock(hidden_channels, activation="gelu") for _ in range(num_residual_blocks)]
        )
        self.head = nn.Sequential(
            ConvBlock(hidden_channels, hidden_channels, norm=True, activation="gelu"),
            nn.Conv2d(hidden_channels, image_channels, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
        )

    def _expand_message(self, message_bits: torch.Tensor, height: int, width: int) -> torch.Tensor:
        if message_bits.dim() != 2:
            raise ValueError("Expected message bits to have shape [batch, total_bits]")
        return message_bits.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, height, width)

    def forward(self, cover: torch.Tensor, message_bits: torch.Tensor):
        _, _, height, width = cover.shape
        message_map = self._expand_message(message_bits, height, width)

        image_features = self.image_stem(cover)
        message_features = self.message_projection(message_map)
        fused = self.fusion(torch.cat([image_features, message_features], dim=1))
        encoded_features = self.body(fused)

        residual = self.head(encoded_features) * self.residual_factor
        stego = torch.clamp(cover + residual, min=0.0, max=1.0)
        return stego, residual


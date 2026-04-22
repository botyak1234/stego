from __future__ import annotations

import torch.nn as nn


def _group_count(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


def make_norm(channels: int, enabled: bool = True) -> nn.Module:
    if not enabled:
        return nn.Identity()
    return nn.GroupNorm(_group_count(channels), channels)


def make_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "gelu":
        return nn.GELU()
    if name == "lrelu":
        return nn.LeakyReLU(0.2, inplace=True)
    raise ValueError(f"Unsupported activation: {name}")


class ConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        norm: bool = True,
        activation: str = "relu",
        spectral: bool = False,
    ) -> None:
        super().__init__()
        conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=not norm,
        )
        if spectral:
            conv = nn.utils.spectral_norm(conv)

        self.block = nn.Sequential(
            conv,
            make_norm(out_channels, enabled=norm),
            make_activation(activation),
        )

    def forward(self, x):
        return self.block(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, activation: str = "relu") -> None:
        super().__init__()
        self.layers = nn.Sequential(
            ConvBlock(channels, channels, norm=True, activation=activation),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1),
            make_norm(channels, enabled=True),
        )
        self.activation = make_activation(activation)

    def forward(self, x):
        return self.activation(x + self.layers(x))


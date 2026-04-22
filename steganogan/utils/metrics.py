from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def bit_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    predictions = (torch.sigmoid(logits) >= 0.5).float()
    return (predictions == targets).float().mean().item()


def message_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    predictions = (torch.sigmoid(logits) >= 0.5).float()
    exact_matches = (predictions == targets).all(dim=1).float()
    return exact_matches.mean().item()


def psnr(reference: torch.Tensor, estimate: torch.Tensor) -> float:
    mse = F.mse_loss(estimate, reference).item()
    if mse <= 1e-12:
        return float("inf")
    return 10.0 * math.log10(1.0 / mse)


def ssim(reference: torch.Tensor, estimate: torch.Tensor, window_size: int = 3) -> float:
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    padding = window_size // 2

    mu_x = F.avg_pool2d(reference, kernel_size=window_size, stride=1, padding=padding)
    mu_y = F.avg_pool2d(estimate, kernel_size=window_size, stride=1, padding=padding)

    sigma_x = F.avg_pool2d(reference * reference, window_size, 1, padding) - mu_x.pow(2)
    sigma_y = F.avg_pool2d(estimate * estimate, window_size, 1, padding) - mu_y.pow(2)
    sigma_xy = F.avg_pool2d(reference * estimate, window_size, 1, padding) - (mu_x * mu_y)

    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x.pow(2) + mu_y.pow(2) + c1) * (sigma_x + sigma_y + c2)
    score = numerator / (denominator + 1e-8)
    return score.mean().item()


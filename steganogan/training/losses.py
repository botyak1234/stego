from __future__ import annotations

import torch
import torch.nn.functional as F


def discriminator_loss(
    real_logits: torch.Tensor,
    fake_logits: torch.Tensor,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    real_targets = torch.full_like(real_logits, 1.0 - label_smoothing)
    fake_targets = torch.zeros_like(fake_logits)
    real_loss = F.binary_cross_entropy_with_logits(real_logits, real_targets)
    fake_loss = F.binary_cross_entropy_with_logits(fake_logits, fake_targets)
    return 0.5 * (real_loss + fake_loss)


def generator_losses(
    cover: torch.Tensor,
    stego: torch.Tensor,
    message_logits: torch.Tensor,
    message_bits: torch.Tensor,
    discriminator_logits: torch.Tensor,
    lambda_adv: float,
    lambda_recon: float,
    lambda_message: float,
) -> dict[str, torch.Tensor]:
    adv_targets = torch.ones_like(discriminator_logits)
    adversarial = F.binary_cross_entropy_with_logits(discriminator_logits, adv_targets)
    reconstruction = F.l1_loss(stego, cover)
    message = F.binary_cross_entropy_with_logits(message_logits, message_bits)
    total = (
        lambda_adv * adversarial
        + lambda_recon * reconstruction
        + lambda_message * message
    )
    return {
        "total": total,
        "adversarial": adversarial,
        "reconstruction": reconstruction,
        "message": message,
    }


from __future__ import annotations

from pathlib import Path

import torch

from steganogan.factory import build_models
from steganogan.utils.codec import TextBitCodec


def save_checkpoint(
    checkpoint_path: str | Path,
    encoder,
    decoder,
    discriminator,
    generator_optimizer,
    discriminator_optimizer,
    config: dict,
    codec: TextBitCodec,
    epoch: int,
    history: list[dict],
    global_step: int,
) -> Path:
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "global_step": global_step,
            "config": config,
            "codec": codec.to_config(),
            "history": history,
            "encoder_state_dict": encoder.state_dict(),
            "decoder_state_dict": decoder.state_dict(),
            "discriminator_state_dict": discriminator.state_dict(),
            "generator_optimizer_state_dict": generator_optimizer.state_dict(),
            "discriminator_optimizer_state_dict": discriminator_optimizer.state_dict(),
        },
        checkpoint_path,
    )
    return checkpoint_path


def load_checkpoint(checkpoint_path: str | Path, map_location="cpu") -> dict:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    return torch.load(checkpoint_path, map_location=map_location)


def restore_from_checkpoint(checkpoint_path: str | Path, device: torch.device):
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    config = checkpoint["config"]
    codec = TextBitCodec.from_config(checkpoint["codec"])
    encoder, decoder, discriminator = build_models(config, codec)

    encoder.load_state_dict(checkpoint["encoder_state_dict"])
    decoder.load_state_dict(checkpoint["decoder_state_dict"])
    discriminator.load_state_dict(checkpoint["discriminator_state_dict"])

    encoder = encoder.to(device)
    decoder = decoder.to(device)
    discriminator = discriminator.to(device)
    return checkpoint, config, codec, encoder, decoder, discriminator


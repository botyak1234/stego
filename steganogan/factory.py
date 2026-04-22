from __future__ import annotations

import torch

from steganogan.models.decoder import StegaDecoder
from steganogan.models.discriminator import StegaDiscriminator
from steganogan.models.encoder import StegaEncoder
from steganogan.utils.codec import TextBitCodec


def build_codec(config: dict) -> TextBitCodec:
    dataset_cfg = config["dataset"]
    return TextBitCodec(
        max_message_bytes=dataset_cfg["max_message_bytes"],
        length_prefix_bits=dataset_cfg["length_prefix_bits"],
    )


def build_models(config: dict, codec: TextBitCodec):
    model_cfg = config["model"]

    encoder = StegaEncoder(
        message_bits=codec.total_bits,
        hidden_channels=model_cfg["hidden_channels"],
        num_residual_blocks=model_cfg["encoder_blocks"],
        residual_factor=model_cfg["residual_factor"],
    )
    decoder = StegaDecoder(
        message_bits=codec.total_bits,
        hidden_channels=model_cfg["hidden_channels"],
        num_residual_blocks=model_cfg["decoder_blocks"],
    )
    discriminator = StegaDiscriminator(
        base_channels=model_cfg["discriminator_channels"],
    )
    return encoder, decoder, discriminator


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device_name)


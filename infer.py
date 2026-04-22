from __future__ import annotations

import argparse
from pathlib import Path

import torch

from steganogan.factory import resolve_device
from steganogan.utils.checkpoint import restore_from_checkpoint
from steganogan.utils.io import load_image_as_tensor, save_tensor_image


def parse_args():
    parser = argparse.ArgumentParser(description="Embed or extract text using a trained SteganoGAN checkpoint.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    embed = subparsers.add_parser("embed", help="Embed text into a cover image.")
    embed.add_argument("--checkpoint", required=True, type=str)
    embed.add_argument("--cover", required=True, type=str)
    embed.add_argument("--text", required=True, type=str)
    embed.add_argument("--output", required=True, type=str)
    embed.add_argument("--device", default="auto", type=str)

    extract = subparsers.add_parser("extract", help="Extract text from a stego image.")
    extract.add_argument("--checkpoint", required=True, type=str)
    extract.add_argument("--stego", required=True, type=str)
    extract.add_argument("--device", default="auto", type=str)

    return parser.parse_args()


def run_embed(args) -> None:
    device = resolve_device(args.device)
    _, config, codec, encoder, decoder, _ = restore_from_checkpoint(args.checkpoint, device=device)

    encoder.eval()
    decoder.eval()

    image = load_image_as_tensor(args.cover, image_size=config["dataset"]["image_size"]).to(device)
    bits = codec.text_to_tensor(args.text).unsqueeze(0).to(device)

    with torch.no_grad():
        stego, _ = encoder(image, bits)
        logits = decoder(stego)

    output_path = save_tensor_image(stego, args.output)
    decoded = codec.bits_to_text(logits[0].cpu())
    print(f"Saved stego image to {output_path}")
    print(f"Decoded text check: {decoded}")


def run_extract(args) -> None:
    device = resolve_device(args.device)
    _, config, codec, _, decoder, _ = restore_from_checkpoint(args.checkpoint, device=device)

    decoder.eval()
    image = load_image_as_tensor(args.stego, image_size=config["dataset"]["image_size"]).to(device)

    with torch.no_grad():
        logits = decoder(image)
    print(codec.bits_to_text(logits[0].cpu()))


def main():
    args = parse_args()
    if args.command == "embed":
        run_embed(args)
    else:
        run_extract(args)


if __name__ == "__main__":
    main()


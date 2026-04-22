from __future__ import annotations

import argparse
from pathlib import Path

import torch

from steganogan.config import ensure_experiment_dirs, load_config, save_config
from steganogan.data import create_dataloaders
from steganogan.factory import build_codec, build_models, resolve_device
from steganogan.training import SteganoTrainer
from steganogan.utils.checkpoint import load_checkpoint
from steganogan.utils.seed import seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="Train SteganoGAN on COCO val2017.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override experiment output directory.")
    parser.add_argument("--device", type=str, default=None, help="Override device, e.g. cpu or cuda.")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    if args.output_dir:
        config["experiment"]["output_dir"] = args.output_dir
    if args.device:
        config["training"]["device"] = args.device

    output_dirs = ensure_experiment_dirs(config)
    save_config(config, output_dirs["output_dir"] / "resolved_config.yaml")

    seed_everything(config["training"]["seed"])
    device = resolve_device(config["training"]["device"])
    codec = build_codec(config)
    train_loader, val_loader = create_dataloaders(config, codec)
    encoder, decoder, discriminator = build_models(config, codec)

    encoder = encoder.to(device)
    decoder = decoder.to(device)
    discriminator = discriminator.to(device)

    learning_rate = config["training"]["learning_rate"]
    beta1, beta2 = config["training"]["betas"]
    generator_optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=learning_rate,
        betas=(beta1, beta2),
    )
    discriminator_optimizer = torch.optim.Adam(
        discriminator.parameters(),
        lr=learning_rate,
        betas=(beta1, beta2),
    )

    trainer = SteganoTrainer(
        encoder=encoder,
        decoder=decoder,
        discriminator=discriminator,
        generator_optimizer=generator_optimizer,
        discriminator_optimizer=discriminator_optimizer,
        codec=codec,
        config=config,
        device=device,
        output_dirs=output_dirs,
    )

    if args.resume:
        checkpoint = load_checkpoint(args.resume, map_location=device)
        encoder.load_state_dict(checkpoint["encoder_state_dict"])
        decoder.load_state_dict(checkpoint["decoder_state_dict"])
        discriminator.load_state_dict(checkpoint["discriminator_state_dict"])
        generator_optimizer.load_state_dict(checkpoint["generator_optimizer_state_dict"])
        discriminator_optimizer.load_state_dict(checkpoint["discriminator_optimizer_state_dict"])
        trainer.global_step = checkpoint.get("global_step", 0)

    history = trainer.fit(train_loader, val_loader)
    if history:
        last_epoch = history[-1]
        print(f"Training completed. Last epoch: {last_epoch['epoch']}")
        print(f"Validation bit accuracy: {last_epoch['val']['bit_accuracy']:.4f}")
        print(f"Validation PSNR: {last_epoch['val']['psnr']:.2f} dB")
        print(f"Artifacts: {Path(output_dirs['output_dir'])}")


if __name__ == "__main__":
    main()


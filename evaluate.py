from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from steganogan.config import ensure_experiment_dirs
from steganogan.data.coco import COCOVal2017StegoDataset
from steganogan.factory import resolve_device
from steganogan.utils.checkpoint import restore_from_checkpoint
from steganogan.utils.metrics import bit_accuracy, message_accuracy, psnr, ssim


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained SteganoGAN checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pth checkpoint.")
    parser.add_argument("--images-dir", type=str, default=None, help="Optional override for image directory.")
    parser.add_argument("--captions-path", type=str, default=None, help="Optional override for captions json.")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional override for evaluation batch size.")
    parser.add_argument("--device", type=str, default="auto", help="cpu, cuda, or auto.")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N examples.")
    return parser.parse_args()


def main():
    args = parse_args()
    device = resolve_device(args.device)
    checkpoint, config, codec, encoder, decoder, discriminator = restore_from_checkpoint(
        args.checkpoint,
        device=device,
    )
    output_dirs = ensure_experiment_dirs(config)

    dataset = COCOVal2017StegoDataset(
        images_dir=args.images_dir or config["dataset"]["images_dir"],
        codec=codec,
        captions_path=args.captions_path or config["dataset"].get("captions_path"),
        image_size=config["dataset"]["image_size"],
        message_source=config["dataset"]["message_source"],
        random_text_min_chars=config["dataset"]["random_text_min_chars"],
        random_text_max_chars=config["dataset"]["random_text_max_chars"],
        random_flip=False,
        seed=config["training"]["seed"],
    )
    if args.limit is not None:
        dataset.image_paths = dataset.image_paths[: args.limit]

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size or config["evaluation"]["batch_size"],
        shuffle=False,
        num_workers=config["dataset"]["num_workers"],
        pin_memory=config["dataset"]["pin_memory"],
    )

    encoder.eval()
    decoder.eval()
    discriminator.eval()

    totals = {
        "bit_accuracy": 0.0,
        "message_accuracy": 0.0,
        "psnr": 0.0,
        "ssim": 0.0,
    }
    total_items = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="evaluate", leave=False):
            cover = batch["image"].to(device)
            bits = batch["bits"].to(device)
            stego, _ = encoder(cover, bits)
            logits = decoder(stego)
            batch_size = cover.size(0)

            totals["bit_accuracy"] += bit_accuracy(logits, bits) * batch_size
            totals["message_accuracy"] += message_accuracy(logits, bits) * batch_size
            totals["psnr"] += psnr(cover, stego) * batch_size
            totals["ssim"] += ssim(cover, stego) * batch_size
            total_items += batch_size

    report = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "epoch": checkpoint.get("epoch"),
        "num_items": total_items,
        "metrics": {key: value / max(1, total_items) for key, value in totals.items()},
    }
    report_path = output_dirs["reports_dir"] / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved report to {report_path}")


if __name__ == "__main__":
    main()


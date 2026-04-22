from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.optim import Optimizer
from tqdm.auto import tqdm

from steganogan.training.losses import discriminator_loss, generator_losses
from steganogan.utils.checkpoint import save_checkpoint
from steganogan.utils.io import save_tensor_image
from steganogan.utils.metrics import bit_accuracy, message_accuracy, psnr, ssim


@dataclass
class AverageMeter:
    total: float = 0.0
    count: int = 0

    def update(self, value: float, n: int) -> None:
        self.total += value * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.total / max(1, self.count)


class MetricTracker:
    def __init__(self) -> None:
        self.meters: dict[str, AverageMeter] = {}

    def update(self, metrics: dict[str, float], batch_size: int) -> None:
        for key, value in metrics.items():
            if key not in self.meters:
                self.meters[key] = AverageMeter()
            self.meters[key].update(float(value), batch_size)

    def compute(self) -> dict[str, float]:
        return {key: meter.avg for key, meter in self.meters.items()}


class SteganoTrainer:
    def __init__(
        self,
        encoder,
        decoder,
        discriminator,
        generator_optimizer: Optimizer,
        discriminator_optimizer: Optimizer,
        codec,
        config: dict,
        device: torch.device,
        output_dirs: dict,
    ) -> None:
        self.encoder = encoder
        self.decoder = decoder
        self.discriminator = discriminator
        self.generator_optimizer = generator_optimizer
        self.discriminator_optimizer = discriminator_optimizer
        self.codec = codec
        self.config = config
        self.device = device
        self.output_dirs = output_dirs
        self.global_step = 0
        self.best_val_message_loss = float("inf")
        self.history_path = output_dirs["reports_dir"] / "history.jsonl"

    def _move_batch(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        cover = batch["image"].to(self.device, non_blocking=True)
        bits = batch["bits"].to(self.device, non_blocking=True)
        return cover, bits

    def _save_training_sample(
        self,
        cover: torch.Tensor,
        stego: torch.Tensor,
        predicted_logits: torch.Tensor,
        original_texts: list[str],
        epoch: int,
    ) -> None:
        sample_path = self.output_dirs["samples_dir"] / f"epoch_{epoch:03d}_step_{self.global_step:06d}.png"
        save_tensor_image(stego[0], sample_path)

        decoded = self.codec.bits_to_text(predicted_logits[0].detach().cpu())
        metadata_path = sample_path.with_suffix(".txt")
        metadata_path.write_text(
            "\n".join(
                [
                    f"target_text: {original_texts[0]}",
                    f"decoded_text: {decoded}",
                ]
            ),
            encoding="utf-8",
        )

    def _run_epoch(self, dataloader, epoch: int, train: bool) -> dict[str, float]:
        phase = "train" if train else "val"
        tracker = MetricTracker()
        sample_interval = self.config["training"]["sample_interval"]

        self.encoder.train(mode=train)
        self.decoder.train(mode=train)
        self.discriminator.train(mode=train)

        progress = tqdm(
            dataloader,
            desc=f"{phase} epoch {epoch}",
            leave=False,
        )
        for batch in progress:
            cover, bits = self._move_batch(batch)
            batch_size = cover.size(0)

            if train:
                stego_detached, _ = self.encoder(cover, bits)
                real_logits = self.discriminator(cover)
                fake_logits = self.discriminator(stego_detached.detach())

                d_loss = discriminator_loss(
                    real_logits=real_logits,
                    fake_logits=fake_logits,
                    label_smoothing=self.config["training"]["label_smoothing"],
                )
                self.discriminator_optimizer.zero_grad(set_to_none=True)
                d_loss.backward()
                self.discriminator_optimizer.step()

                stego, _ = self.encoder(cover, bits)
                message_logits = self.decoder(stego)
                generator_logits = self.discriminator(stego)
                losses = generator_losses(
                    cover=cover,
                    stego=stego,
                    message_logits=message_logits,
                    message_bits=bits,
                    discriminator_logits=generator_logits,
                    lambda_adv=self.config["training"]["lambda_adv"],
                    lambda_recon=self.config["training"]["lambda_recon"],
                    lambda_message=self.config["training"]["lambda_message"],
                )
                self.generator_optimizer.zero_grad(set_to_none=True)
                losses["total"].backward()
                self.generator_optimizer.step()

                self.global_step += 1
                if sample_interval and self.global_step % sample_interval == 0:
                    self._save_training_sample(
                        cover=cover,
                        stego=stego,
                        predicted_logits=message_logits,
                        original_texts=batch["text"],
                        epoch=epoch,
                    )
            else:
                with torch.no_grad():
                    stego, _ = self.encoder(cover, bits)
                    message_logits = self.decoder(stego)
                    generator_logits = self.discriminator(stego)
                    real_logits = self.discriminator(cover)
                    d_loss = discriminator_loss(
                        real_logits=real_logits,
                        fake_logits=generator_logits,
                        label_smoothing=self.config["training"]["label_smoothing"],
                    )
                    losses = generator_losses(
                        cover=cover,
                        stego=stego,
                        message_logits=message_logits,
                        message_bits=bits,
                        discriminator_logits=generator_logits,
                        lambda_adv=self.config["training"]["lambda_adv"],
                        lambda_recon=self.config["training"]["lambda_recon"],
                        lambda_message=self.config["training"]["lambda_message"],
                    )

            metrics = {
                "generator_total": losses["total"].detach().item(),
                "generator_adv": losses["adversarial"].detach().item(),
                "generator_recon": losses["reconstruction"].detach().item(),
                "message_bce": losses["message"].detach().item(),
                "discriminator_total": d_loss.detach().item(),
                "bit_accuracy": bit_accuracy(message_logits.detach(), bits.detach()),
                "message_accuracy": message_accuracy(message_logits.detach(), bits.detach()),
                "psnr": psnr(cover.detach(), stego.detach()),
                "ssim": ssim(cover.detach(), stego.detach()),
            }
            tracker.update(metrics, batch_size=batch_size)
            progress.set_postfix(
                loss=f"{metrics['generator_total']:.4f}",
                bit_acc=f"{metrics['bit_accuracy']:.3f}",
            )

        return tracker.compute()

    def _append_history(self, summary: dict) -> None:
        with self.history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(summary, ensure_ascii=False) + "\n")

    def fit(self, train_loader, val_loader) -> list[dict]:
        history: list[dict] = []
        epochs = self.config["training"]["epochs"]
        checkpoint_interval = self.config["training"]["checkpoint_interval"]

        for epoch in range(1, epochs + 1):
            train_metrics = self._run_epoch(train_loader, epoch=epoch, train=True)
            val_metrics = self._run_epoch(val_loader, epoch=epoch, train=False)

            summary = {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
            }
            history.append(summary)
            self._append_history(summary)

            latest_path = self.output_dirs["checkpoints_dir"] / "latest.pth"
            save_checkpoint(
                checkpoint_path=latest_path,
                encoder=self.encoder,
                decoder=self.decoder,
                discriminator=self.discriminator,
                generator_optimizer=self.generator_optimizer,
                discriminator_optimizer=self.discriminator_optimizer,
                config=self.config,
                codec=self.codec,
                epoch=epoch,
                history=history,
                global_step=self.global_step,
            )

            if checkpoint_interval and epoch % checkpoint_interval == 0:
                periodic_path = self.output_dirs["checkpoints_dir"] / f"epoch_{epoch:03d}.pth"
                save_checkpoint(
                    checkpoint_path=periodic_path,
                    encoder=self.encoder,
                    decoder=self.decoder,
                    discriminator=self.discriminator,
                    generator_optimizer=self.generator_optimizer,
                    discriminator_optimizer=self.discriminator_optimizer,
                    config=self.config,
                    codec=self.codec,
                    epoch=epoch,
                    history=history,
                    global_step=self.global_step,
                )

            if val_metrics["message_bce"] < self.best_val_message_loss:
                self.best_val_message_loss = val_metrics["message_bce"]
                best_path = self.output_dirs["checkpoints_dir"] / "best_message.pth"
                save_checkpoint(
                    checkpoint_path=best_path,
                    encoder=self.encoder,
                    decoder=self.decoder,
                    discriminator=self.discriminator,
                    generator_optimizer=self.generator_optimizer,
                    discriminator_optimizer=self.discriminator_optimizer,
                    config=self.config,
                    codec=self.codec,
                    epoch=epoch,
                    history=history,
                    global_step=self.global_step,
                )
        return history


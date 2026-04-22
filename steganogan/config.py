from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "experiment": {
        "name": "steganogan_coco_val2017",
        "output_dir": "./runs/steganogan_coco_val2017",
    },
    "dataset": {
        "images_dir": "./data/coco/val2017",
        "captions_path": "./data/coco/annotations/captions_val2017.json",
        "image_size": 128,
        "train_split": 0.9,
        "message_source": "captions",
        "max_message_bytes": 32,
        "length_prefix_bits": 16,
        "random_text_min_chars": 12,
        "random_text_max_chars": 48,
        "num_workers": 2,
        "pin_memory": True,
    },
    "model": {
        "hidden_channels": 64,
        "encoder_blocks": 4,
        "decoder_blocks": 4,
        "discriminator_channels": 64,
        "residual_factor": 0.1,
    },
    "training": {
        "seed": 42,
        "device": "auto",
        "batch_size": 8,
        "epochs": 20,
        "learning_rate": 1e-4,
        "betas": [0.5, 0.999],
        "lambda_adv": 0.01,
        "lambda_recon": 6.0,
        "lambda_message": 1.0,
        "label_smoothing": 0.0,
        "checkpoint_interval": 1,
        "sample_interval": 100,
    },
    "evaluation": {
        "batch_size": 8,
        "num_examples": 8,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    config = copy.deepcopy(DEFAULT_CONFIG)
    if config_path is None:
        return config

    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as handle:
        user_config = yaml.safe_load(handle) or {}
    return _deep_merge(config, user_config)


def save_config(config: dict[str, Any], output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)
    return output_path


def ensure_experiment_dirs(config: dict[str, Any]) -> dict[str, Path]:
    output_dir = Path(config["experiment"]["output_dir"]).resolve()
    checkpoints_dir = output_dir / "checkpoints"
    samples_dir = output_dir / "samples"
    reports_dir = output_dir / "reports"

    for directory in (output_dir, checkpoints_dir, samples_dir, reports_dir):
        directory.mkdir(parents=True, exist_ok=True)

    return {
        "output_dir": output_dir,
        "checkpoints_dir": checkpoints_dir,
        "samples_dir": samples_dir,
        "reports_dir": reports_dir,
    }


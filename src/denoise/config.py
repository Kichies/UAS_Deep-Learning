"""Training configuration loaded from YAML."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(kw_only=True)
class TrainConfig:
    name: str
    model: str  # "dncnn" | "nafnet_lite"
    model_kwargs: dict = field(default_factory=dict)
    patch_dir: str
    val_dir: str
    out_dir: str
    patch_size: int = 128
    batch_size: int = 16
    num_iters: int
    lr: float
    lr_min: float = 1e-6
    seed: int = 42
    amp: bool = True
    val_every: int = 2000
    ckpt_every_min: float = 30.0
    num_workers: int = 2
    # GAN-only (model C)
    init_from: str | None = None
    lambda_adv: float | None = None
    d_kwargs: dict | None = None


def load_config(path: str) -> TrainConfig:
    """Load a YAML file into a TrainConfig. Unknown keys raise TypeError."""
    with open(Path(path), "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return TrainConfig(**data)

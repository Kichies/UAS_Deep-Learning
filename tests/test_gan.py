import math
from pathlib import Path

import pandas as pd
import pytest
import torch

from denoise.models.registry import build_model
from denoise.train.gan import train_gan


def load_generator_from(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    g = build_model("dncnn", depth=3, width=8)
    g.load_state_dict(ckpt["model"])
    return g


def test_gan_step_updates_both_nets(tiny_gan_cfg):
    out = train_gan(tiny_gan_cfg, max_steps=3, device="cpu")
    assert out["step"] == 3 and math.isfinite(out["last_loss_g"]) and math.isfinite(out["last_loss_d"])
    log = pd.read_csv(Path(tiny_gan_cfg.out_dir) / "log.csv")
    assert list(log.columns) == ["step", "loss_l1", "loss_adv", "loss_d", "val_psnr", "sec_per_iter"]
    init = load_generator_from(tiny_gan_cfg.init_from)
    after = load_generator_from(Path(tiny_gan_cfg.out_dir) / "last.pt")
    assert any(not torch.equal(a, b) for a, b in zip(init.state_dict().values(), after.state_dict().values()))
    ck = torch.load(Path(tiny_gan_cfg.out_dir) / "last.pt", weights_only=False)
    assert len(ck["opt_d"]["state"]) > 0 and len(ck["opt"]["state"]) > 0  # both optimisers stepped


def test_gan_starts_from_b_weights(tiny_gan_cfg):
    g = load_generator_from(tiny_gan_cfg.init_from)
    train_gan(tiny_gan_cfg, max_steps=0, device="cpu")
    g0 = load_generator_from(Path(tiny_gan_cfg.out_dir) / "last.pt")
    assert all(torch.equal(a, b) for a, b in zip(g.state_dict().values(), g0.state_dict().values()))


def test_resume_restores_discriminator(tiny_gan_cfg):
    train_gan(tiny_gan_cfg, max_steps=2, device="cpu")
    ck = torch.load(Path(tiny_gan_cfg.out_dir) / "last.pt", weights_only=False)
    assert "disc" in ck and "opt_d" in ck and "sched_d" in ck
    assert train_gan(tiny_gan_cfg, resume=True, max_steps=4, device="cpu")["step"] == 4
    log = pd.read_csv(Path(tiny_gan_cfg.out_dir) / "log.csv")
    assert log.step.tolist() == [1, 2, 3, 4]


def test_nan_loss_stops_run(tiny_gan_cfg, monkeypatch):
    monkeypatch.setattr("denoise.train.gan.g_hinge_loss", lambda f: torch.tensor(float("nan")))
    with pytest.raises(FloatingPointError, match="non-finite loss at step 1"):
        train_gan(tiny_gan_cfg, max_steps=2, device="cpu")
    assert not (Path(tiny_gan_cfg.out_dir) / "last.pt").exists()


def test_saves_step_and_best_checkpoints(tiny_gan_cfg):
    train_gan(tiny_gan_cfg, max_steps=5, device="cpu")  # val_every=5
    out = Path(tiny_gan_cfg.out_dir)
    assert (out / "step_5.pt").exists() and (out / "best.pt").exists()


def test_gan_max_hours_stops_early_and_resume_continues(tiny_gan_cfg):
    out = train_gan(tiny_gan_cfg, max_steps=50, max_hours=1e-9, device="cpu")
    assert out["step"] == 1
    out_dir = Path(tiny_gan_cfg.out_dir)
    assert torch.load(out_dir / "last.pt", weights_only=False)["step"] == 1
    out = train_gan(tiny_gan_cfg, resume=True, max_steps=3, device="cpu")
    assert out["step"] == 3


def test_gan_existing_run_is_protected_unless_overwrite(tiny_gan_cfg):
    train_gan(tiny_gan_cfg, max_steps=2, device="cpu")
    with pytest.raises(FileExistsError, match="--resume"):
        train_gan(tiny_gan_cfg, max_steps=1, device="cpu")
    out = train_gan(tiny_gan_cfg, max_steps=1, overwrite=True, device="cpu")
    assert out["step"] == 1
    assert pd.read_csv(Path(tiny_gan_cfg.out_dir) / "log.csv").step.tolist() == [1]

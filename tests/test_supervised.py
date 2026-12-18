from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import torch

from denoise.train.checkpoint import save_checkpoint
from denoise.train.supervised import train_supervised


def test_loss_decreases_on_tiny_run(tiny_cfg):
    train_supervised(tiny_cfg, max_steps=60, device="cpu")
    log = pd.read_csv(Path(tiny_cfg.out_dir) / "log.csv")
    assert list(log.columns) == ["step", "loss", "lr", "val_psnr", "sec_per_iter"]
    assert log.loss.iloc[-5:].mean() < log.loss.iloc[:5].mean()


def test_resume_continues_step_counter(tiny_cfg):
    train_supervised(tiny_cfg, max_steps=10, device="cpu")
    out = train_supervised(tiny_cfg, resume=True, max_steps=15, device="cpu")
    assert out["step"] == 15
    assert (Path(tiny_cfg.out_dir) / "last.pt").exists()
    log = pd.read_csv(Path(tiny_cfg.out_dir) / "log.csv")
    assert log.step.tolist() == list(range(1, 16))


def test_same_seed_same_first_loss(tiny_cfg, tmp_path):
    a = train_supervised(tiny_cfg, max_steps=1, device="cpu")["last_loss"]
    b = train_supervised(replace(tiny_cfg, out_dir=str(tmp_path / "b")), max_steps=1, device="cpu")["last_loss"]
    assert a == pytest.approx(b)


def test_zero_steps_still_writes_last_pt(tiny_cfg):
    out = train_supervised(tiny_cfg, max_steps=0, device="cpu")
    assert out["step"] == 0
    assert (Path(tiny_cfg.out_dir) / "last.pt").exists()


def test_best_pt_tracks_best_val_psnr(tiny_cfg):
    out = train_supervised(tiny_cfg, max_steps=10, device="cpu")
    best = torch.load(Path(tiny_cfg.out_dir) / "best.pt", map_location="cpu")
    assert best["best_psnr"] == pytest.approx(out["best_psnr"])
    log = pd.read_csv(Path(tiny_cfg.out_dir) / "log.csv")
    assert out["best_psnr"] == pytest.approx(log.val_psnr.max())


def test_resume_without_checkpoint_raises(tiny_cfg):
    with pytest.raises(FileNotFoundError):
        train_supervised(tiny_cfg, resume=True, max_steps=1, device="cpu")


def test_resume_restores_optimizer_scheduler_and_best_psnr(tiny_cfg, tmp_path):
    train_supervised(tiny_cfg, max_steps=10, device="cpu")
    out_dir = Path(tiny_cfg.out_dir)
    # plant an unbeatable best_psnr sentinel in last.pt; the resumed run must carry it over
    ckpt = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
    ckpt["best_psnr"] = 1e9
    save_checkpoint(out_dir / "last.pt", ckpt.pop("step"), ckpt)
    best_before = (out_dir / "best.pt").read_bytes()
    out = train_supervised(tiny_cfg, resume=True, max_steps=15, device="cpu")
    ref_cfg = replace(tiny_cfg, out_dir=str(tmp_path / "ref"))
    train_supervised(ref_cfg, max_steps=15, device="cpu")

    log = pd.read_csv(Path(tiny_cfg.out_dir) / "log.csv").set_index("step")
    ref = pd.read_csv(Path(ref_cfg.out_dir) / "log.csv").set_index("step")
    # scheduler state survived: lr continues the cosine curve instead of restarting at cfg.lr
    assert log.lr.loc[11] < tiny_cfg.lr
    assert log.lr.loc[11:15].tolist() == pytest.approx(ref.lr.loc[11:15].tolist())
    # optimizer state survived: AdamW's per-parameter step counter keeps counting
    ckpt = torch.load(Path(tiny_cfg.out_dir) / "last.pt", map_location="cpu", weights_only=False)
    assert {int(v["step"]) for v in ckpt["opt"]["state"].values()} == {15}
    assert ckpt["sched"]["last_epoch"] == 15
    # best_psnr carried over from the checkpoint, so val@15 cannot beat it or overwrite best.pt
    assert out["best_psnr"] == pytest.approx(1e9)
    assert (out_dir / "best.pt").read_bytes() == best_before


def test_max_hours_stops_early_and_resume_continues(tiny_cfg):
    out = train_supervised(tiny_cfg, max_steps=50, max_hours=1e-9, device="cpu")
    assert out["step"] == 1
    out_dir = Path(tiny_cfg.out_dir)
    assert (out_dir / "last.pt").exists()
    ck = torch.load(out_dir / "last.pt", weights_only=False)
    assert ck["step"] == 1
    assert pd.read_csv(out_dir / "log.csv").val_psnr.notna().iloc[-1]  # validated at the final step
    out = train_supervised(tiny_cfg, resume=True, max_steps=4, device="cpu")
    assert out["step"] == 4
    assert pd.read_csv(out_dir / "log.csv").step.tolist() == [1, 2, 3, 4]


def test_existing_run_is_protected_unless_resume_or_overwrite(tiny_cfg):
    out_dir = Path(tiny_cfg.out_dir)
    train_supervised(tiny_cfg, max_steps=6, device="cpu")  # writes step_5.pt, best.pt, last.pt
    with pytest.raises(FileExistsError, match="--overwrite"):
        train_supervised(tiny_cfg, max_steps=1, device="cpu")
    assert torch.load(out_dir / "last.pt", weights_only=False)["step"] == 6  # untouched
    out = train_supervised(tiny_cfg, max_steps=2, overwrite=True, device="cpu")
    assert out["step"] == 2
    assert not list(out_dir.glob("step_*.pt"))
    assert pd.read_csv(out_dir / "log.csv").step.tolist() == [1, 2]

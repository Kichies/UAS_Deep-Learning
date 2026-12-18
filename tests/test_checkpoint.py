import torch
from torch import nn

from denoise.train.checkpoint import load_checkpoint, save_checkpoint


def test_checkpoint_roundtrip(tmp_path):
    m = nn.Linear(2, 2)
    opt = torch.optim.AdamW(m.parameters())
    opt.step()
    save_checkpoint(tmp_path / "c.pt", 7, {"model": m.state_dict(), "opt": opt.state_dict(), "best_psnr": 30.0})
    m2 = nn.Linear(2, 2)
    opt2 = torch.optim.AdamW(m2.parameters())
    step, extra = load_checkpoint(tmp_path / "c.pt", {"model": m2, "opt": opt2})
    assert step == 7 and extra["best_psnr"] == 30.0 and torch.equal(m.weight, m2.weight)


def test_save_is_atomic_and_leaves_no_tmp(tmp_path):
    save_checkpoint(tmp_path / "c.pt", 1, {"model": nn.Linear(1, 1).state_dict()})
    assert (tmp_path / "c.pt").exists() and not (tmp_path / "c.pt.tmp").exists()


def test_load_only_requested_keys(tmp_path):
    m = nn.Linear(2, 2)
    save_checkpoint(tmp_path / "c.pt", 3, {"model": m.state_dict(), "disc": nn.Linear(1, 1).state_dict()})
    m2 = nn.Linear(2, 2)
    step, _ = load_checkpoint(tmp_path / "c.pt", {"model": m2})
    assert step == 3 and torch.equal(m.weight, m2.weight)


def test_scaler_state_mismatch_is_skipped(tmp_path):
    off = torch.amp.GradScaler("cpu", enabled=False)
    on = torch.amp.GradScaler("cpu", enabled=True)
    assert off.state_dict() == {} and on.state_dict() != {}
    # CPU-saved (empty) state into an enabled scaler: no error, scaler keeps its fresh state
    save_checkpoint(tmp_path / "a.pt", 1, {"scaler": off.state_dict()})
    fresh = torch.amp.GradScaler("cpu", enabled=True)
    load_checkpoint(tmp_path / "a.pt", {"scaler": fresh})
    assert fresh.state_dict() == on.state_dict()
    # enabled state into a disabled scaler: no error either
    save_checkpoint(tmp_path / "b.pt", 1, {"scaler": on.state_dict()})
    load_checkpoint(tmp_path / "b.pt", {"scaler": torch.amp.GradScaler("cpu", enabled=False)})
    # matching enabled scalers still restore
    s = torch.amp.GradScaler("cpu", enabled=True, init_scale=8.0)
    save_checkpoint(tmp_path / "c.pt", 1, {"scaler": s.state_dict()})
    again = torch.amp.GradScaler("cpu", enabled=True)
    load_checkpoint(tmp_path / "c.pt", {"scaler": again})
    assert again.get_scale() == 8.0

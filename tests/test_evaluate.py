import csv
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from denoise.evaluate import RESULT_COLUMNS, append_result, evaluate, run_eval
from denoise.models.dncnn import DnCNN

ROOT = Path(__file__).resolve().parents[1]


def test_identity_on_clean_pairs_is_perfect(clean_loader):
    r = evaluate(nn.Identity(), clean_loader, "cpu", lpips=None)
    assert math.isinf(r["psnr"]) and r["ssim"] == pytest.approx(1.0, abs=1e-5)
    assert "lpips" not in r


def test_mean_psnr_ignores_infinite_values(tmp_path):
    class Half(nn.Module):  # perfect on image 0, wrong on image 1
        def forward(self, x):
            out = x.clone()
            out[1:] = (out[1:] + 0.1).clamp(0, 1)
            return out

    gt = torch.rand(2, 3, 16, 16) * 0.5 + 0.2
    loader = DataLoader(list(zip(gt, gt)), batch_size=2)
    r = evaluate(Half(), loader, "cpu", lpips=None)
    assert math.isfinite(r["psnr"]) and r["psnr"] == pytest.approx(20.0, abs=0.1)


def test_lpips_key_when_metric_given(clean_loader):
    calls = []

    def fake(pred, target):
        calls.append(1)
        return torch.full((pred.shape[0],), 0.25)

    r = evaluate(nn.Identity(), clean_loader, "cpu", lpips=fake)
    assert r["lpips"] == pytest.approx(0.25) and calls


def test_append_result_writes_header_once(tmp_path):
    p = tmp_path / "r.csv"
    row = dict.fromkeys(RESULT_COLUMNS, 0)
    append_result(p, row)
    append_result(p, row)
    assert p.read_text().count("model,checkpoint") == 1
    assert RESULT_COLUMNS == [
        "model", "checkpoint", "testset", "params", "psnr", "ssim", "lpips",
        "median_ms", "p90_ms", "threads", "cpu",
    ]
    assert next(csv.reader(p.open())) == RESULT_COLUMNS


def test_run_eval_end_to_end_on_tiny_checkpoint(tiny_cfg, tmp_path):
    from dataclasses import asdict

    import yaml

    from denoise.train.supervised import train_supervised

    train_supervised(tiny_cfg, max_steps=2, device="cpu")
    cfg_path = tmp_path / "tiny.yaml"
    cfg_path.write_text(yaml.safe_dump(asdict(tiny_cfg)))
    out = tmp_path / "res" / "results.csv"
    row = run_eval(
        config=str(cfg_path), ckpt=str(Path(tiny_cfg.out_dir) / "last.pt"),
        patch_dir=tiny_cfg.val_dir, out=str(out), use_lpips=False,
        timing=dict(size=(32, 32), threads=1, warmup=1, runs=2),
    )
    assert row["model"] == "tiny" and row["testset"] == Path(tiny_cfg.val_dir).name
    assert row["params"] == sum(p.numel() for p in DnCNN(depth=3, width=8).parameters())
    assert row["psnr"] > 0 and 0 < row["ssim"] <= 1 and row["median_ms"] > 0
    assert row["lpips"] == ""
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 1 and list(rows[0]) == RESULT_COLUMNS


def test_run_eval_noisy_identity_row(tiny_cfg, tmp_path):
    out = tmp_path / "results.csv"
    row = run_eval(model="noisy", patch_dir=tiny_cfg.val_dir, out=str(out), use_lpips=False)
    assert row["model"] == "noisy" and row["params"] == 0
    assert row["median_ms"] == "" and row["p90_ms"] == "" and row["threads"] == ""


def test_run_eval_requires_exactly_one_source(tiny_cfg, tmp_path):
    with pytest.raises(ValueError):
        run_eval(model="noisy", out=str(tmp_path / "r.csv"), use_lpips=False)
    with pytest.raises(ValueError):
        run_eval(model="noisy", patch_dir=tiny_cfg.val_dir, val_noisy="a", val_gt="b",
                 out=str(tmp_path / "r.csv"), use_lpips=False)


def test_run_eval_on_mat_blocks(tiny_mat_files, tmp_path):
    out = tmp_path / "r.csv"
    row = run_eval(model="noisy", val_noisy=tiny_mat_files[0], val_gt=tiny_mat_files[1],
                   out=str(out), use_lpips=False)
    assert row["testset"] == "sidd_val_blocks"


def test_cli_help_runs():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "eval.py"), "--help"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "--patch-dir" in r.stdout

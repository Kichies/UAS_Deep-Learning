"""Evaluation of a denoiser on a test loader, results-table helpers and the `run_eval` driver."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Callable

import torch
from torch import nn
from torch.utils.data import DataLoader

from denoise.metrics import psnr, ssim

RESULT_COLUMNS: list[str] = [
    "model", "checkpoint", "testset", "params", "psnr", "ssim", "lpips",
    "median_ms", "p90_ms", "threads", "cpu",
]

SIDD_BLOCKS_TESTSET = "sidd_val_blocks"


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    lpips: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None,
) -> dict[str, float]:
    """Mean PSNR / SSIM (and LPIPS when given) over all images.

    PSNR averages the finite per-image values; it is inf only if every image is identical to GT.
    """
    model = model.to(device).eval()
    psnr_vals: list[torch.Tensor] = []
    ssim_vals: list[torch.Tensor] = []
    lpips_vals: list[torch.Tensor] = []
    for noisy, gt in loader:
        noisy, gt = noisy.to(device), gt.to(device)
        pred = model(noisy)
        psnr_vals.append(psnr(pred, gt).cpu())
        ssim_vals.append(ssim(pred.clamp(0.0, 1.0), gt).cpu())
        if lpips is not None:
            lpips_vals.append(lpips(pred, gt).cpu())
    p = torch.cat(psnr_vals)
    finite = p[torch.isfinite(p)]
    out = {
        "psnr": float(finite.mean()) if len(finite) else math.inf,
        "ssim": float(torch.cat(ssim_vals).mean()),
    }
    if lpips is not None:
        out["lpips"] = float(torch.cat(lpips_vals).mean())
    return out


def append_result(csv_path: Path, row: dict) -> None:
    """Append `row` to the CSV (header written on first write, columns in RESULT_COLUMNS order)."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in RESULT_COLUMNS})


def run_eval(
    *,
    out: str,
    model: str | None = None,
    config: str | None = None,
    ckpt: str | None = None,
    label: str | None = None,
    val_noisy: str | None = None,
    val_gt: str | None = None,
    patch_dir: str | None = None,
    use_lpips: bool = True,
    device: str = "cpu",
    batch_size: int = 8,
    timing: dict | None = None,
) -> dict:
    """Evaluate one model on one test source, append a row to `out` and return it.

    Model: `model="noisy"` (identity, params 0, timing skipped) or `config` + `ckpt`.
    Test source: exactly one of (`val_noisy` and `val_gt`) or `patch_dir`.
    """
    from denoise.data.dataset import PatchDataset, ValBlocksDataset
    from denoise.models.registry import build_model, count_params
    from denoise.timing import cpu_inference_time
    from denoise.train.supervised import patch_side

    has_mat = val_noisy is not None or val_gt is not None
    if has_mat == (patch_dir is not None):
        raise ValueError("give exactly one test source: --val-noisy/--val-gt or --patch-dir")
    if has_mat and (val_noisy is None or val_gt is None):
        raise ValueError("--val-noisy and --val-gt must be given together")

    if has_mat:
        ds = ValBlocksDataset(val_noisy, val_gt)
        testset = SIDD_BLOCKS_TESTSET
    else:
        ds = PatchDataset(patch_dir, crop=patch_side(patch_dir), augment=False)
        testset = Path(patch_dir).resolve().name

    if model == "noisy":
        net, ckpt_name, default_label = nn.Identity(), "", "noisy"
    else:
        if model is not None or config is None or ckpt is None:
            raise ValueError("a real model needs --config and --ckpt (or use --model noisy)")
        from denoise.config import load_config

        cfg = load_config(config)
        net = build_model(cfg.model, **cfg.model_kwargs)
        state = torch.load(ckpt, map_location="cpu")
        net.load_state_dict(state["model"])
        ckpt_name, default_label = str(ckpt), cfg.name

    lp = None
    if use_lpips:
        from denoise.metrics import LpipsMetric

        lp = LpipsMetric(device=device)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    scores = evaluate(net, loader, device, lp)

    row: dict = {
        "model": label or default_label,
        "checkpoint": ckpt_name,
        "testset": testset,
        "params": count_params(net),
        "psnr": round(scores["psnr"], 4),
        "ssim": round(scores["ssim"], 5),
        "lpips": round(scores["lpips"], 5) if "lpips" in scores else "",
        "median_ms": "", "p90_ms": "", "threads": "", "cpu": "",
    }
    if model != "noisy":
        t = cpu_inference_time(net, **(timing or {}))
        row.update(median_ms=round(t["median_ms"], 2), p90_ms=round(t["p90_ms"], 2),
                   threads=t["threads"], cpu=t["cpu"])
    append_result(Path(out), row)
    return row

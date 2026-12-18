"""Resumable supervised training loop (models A and B): AdamW + cosine decay, L1 loss."""
from __future__ import annotations

import csv
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from denoise.config import TrainConfig
from denoise.data.dataset import PatchDataset, list_patch_names
from denoise.metrics import psnr
from denoise.models.registry import build_model
from denoise.train.checkpoint import load_checkpoint, save_checkpoint
from denoise.train.common import prepare_out_dir, wall_time_up

LOG_COLUMNS = ["step", "loss", "lr", "val_psnr", "sec_per_iter"]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def patch_side(patch_dir: str) -> int:
    """Side length of the stored (square) patches, read from the first file."""
    first = Path(patch_dir) / "noisy" / list_patch_names(patch_dir)[0]
    with Image.open(first) as im:
        return min(im.size)


@torch.no_grad()
def validate(model: torch.nn.Module, loader: DataLoader, device: str) -> float:
    """Mean PSNR over finite per-image values; nan if there are none."""
    model.eval()
    vals: list[torch.Tensor] = []
    for noisy, gt in loader:
        pred = model(noisy.to(device))
        vals.append(psnr(pred.float().cpu(), gt))
    model.train()
    allv = torch.cat(vals)
    allv = allv[torch.isfinite(allv)]
    return float(allv.mean()) if len(allv) else float("nan")


def train_supervised(
    cfg: TrainConfig,
    resume: bool = False,
    max_steps: int | None = None,
    device: str | None = None,
    max_hours: float | None = None,
    overwrite: bool = False,
) -> dict:
    """Train `cfg.model` with L1 loss. Returns {"step", "best_psnr", "last_loss"}.

    `max_steps` caps the absolute step counter; the cosine schedule always uses
    T_max=cfg.num_iters. last.pt is written every `ckpt_every_min` and at the end of
    every run; best.pt holds the weights with the best mean val PSNR.
    `max_hours` stops the loop after that much wall time (validating at the final step).
    A fresh run over an existing last.pt raises FileExistsError unless `overwrite`.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.out_dir)
    prepare_out_dir(out_dir, resume, overwrite)
    start_t = time.monotonic()
    seed_everything(cfg.seed)

    model = build_model(cfg.model, **cfg.model_kwargs).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.999), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.num_iters, eta_min=cfg.lr_min)
    use_amp = cfg.amp and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    step, best_psnr = 0, float("-inf")
    last_pt = out_dir / "last.pt"
    if resume:
        if not last_pt.exists():
            raise FileNotFoundError(f"--resume given but {last_pt} does not exist")
        step, extra = load_checkpoint(last_pt, {"model": model, "opt": opt, "sched": sched, "scaler": scaler})
        best_psnr = float(extra.get("best_psnr", best_psnr))

    target = cfg.num_iters if max_steps is None else min(cfg.num_iters, max_steps)

    train_ds = PatchDataset(cfg.patch_dir, crop=cfg.patch_size, augment=True)
    gen = torch.Generator().manual_seed(cfg.seed + step)  # new batches after a resume
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=len(train_ds) >= cfg.batch_size,
        num_workers=cfg.num_workers,
        generator=gen,
        persistent_workers=cfg.num_workers > 0,
    )
    # R1/R9: validate on the val patch cache (never the SIDD test blocks).
    val_ds = PatchDataset(cfg.val_dir, crop=patch_side(cfg.val_dir), augment=False)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    def state() -> dict:
        return {
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "scaler": scaler.state_dict(),
            "best_psnr": best_psnr,
        }

    log_path = out_dir / "log.csv"
    new_log = not (resume and log_path.exists())
    log_f = open(log_path, "w" if new_log else "a", newline="", encoding="utf-8")
    log = csv.writer(log_f)
    if new_log:
        log.writerow(LOG_COLUMNS)

    last_loss = float("nan")
    last_ckpt_t = time.monotonic()
    model.train()
    try:
        data_iter = iter(train_loader)
        while step < target:
            t0 = time.perf_counter()
            try:
                noisy, gt = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                noisy, gt = next(data_iter)
            noisy, gt = noisy.to(device, non_blocking=True), gt.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.split(":")[0], enabled=use_amp):
                loss = torch.nn.functional.l1_loss(model(noisy), gt)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            lr_used = opt.param_groups[0]["lr"]
            sched.step()
            step += 1
            last_loss = float(loss.item())  # also syncs the GPU so sec_per_iter is honest
            sec = time.perf_counter() - t0

            val = float("nan")
            stop = wall_time_up(start_t, max_hours)
            if step % cfg.val_every == 0 or step == cfg.num_iters or stop:
                val = validate(model, val_loader, device)
                if math.isfinite(val) and val > best_psnr:
                    best_psnr = val
                    save_checkpoint(out_dir / "best.pt", step, {"model": model.state_dict(), "best_psnr": best_psnr})
            log.writerow([step, last_loss, lr_used, "" if math.isnan(val) else val, sec])
            log_f.flush()

            if time.monotonic() - last_ckpt_t >= cfg.ckpt_every_min * 60:
                save_checkpoint(last_pt, step, state())
                last_ckpt_t = time.monotonic()
            if stop:
                break
    finally:
        log_f.close()

    save_checkpoint(last_pt, step, state())
    return {"step": step, "best_psnr": best_psnr, "last_loss": last_loss}

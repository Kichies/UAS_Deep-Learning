"""Resumable GAN fine-tuning loop (model C): generator from B + L1 + small hinge adversarial loss."""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from denoise.config import TrainConfig
from denoise.data.dataset import PatchDataset
from denoise.losses import d_hinge_loss, g_hinge_loss
from denoise.models.patchgan import PatchGANDiscriminator
from denoise.models.registry import build_model
from denoise.train.checkpoint import load_checkpoint, save_checkpoint
from denoise.train.common import prepare_out_dir, wall_time_up
from denoise.train.supervised import patch_side, seed_everything, validate

LOG_COLUMNS = ["step", "loss_l1", "loss_adv", "loss_d", "val_psnr", "sec_per_iter"]


def _check_finite(step: int, **losses: float) -> None:
    if not all(math.isfinite(v) for v in losses.values()):
        raise FloatingPointError(f"non-finite loss at step {step}")


def train_gan(
    cfg: TrainConfig,
    resume: bool = False,
    max_steps: int | None = None,
    device: str | None = None,
    max_hours: float | None = None,
    overwrite: bool = False,
) -> dict:
    """Fine-tune the generator with L1 + lambda_adv * hinge adversarial loss.

    Returns {"step", "best_psnr", "last_loss_g", "last_loss_d"}. The generator starts from the
    "model" weights of `cfg.init_from` (fresh optimisers, step 0) unless `resume`, in which case
    everything is restored from out_dir/last.pt. `max_steps` caps the absolute step counter; the
    cosine schedules always use T_max=cfg.num_iters. last.pt is written every `ckpt_every_min`
    and at the end of every run; best.pt = best mean val PSNR; step_<N>.pt every `val_every`.
    `max_hours` stops the loop after that much wall time (validating at the final step); a fresh
    run over an existing last.pt raises FileExistsError unless `overwrite`.
    A non-finite loss raises FloatingPointError before anything is saved for that step.
    """
    if not cfg.init_from:
        raise ValueError("train_gan requires cfg.init_from (Model B checkpoint)")
    if cfg.lambda_adv is None:
        raise ValueError("train_gan requires cfg.lambda_adv")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.out_dir)
    prepare_out_dir(out_dir, resume, overwrite)
    start_t = time.monotonic()
    seed_everything(cfg.seed)

    model = build_model(cfg.model, **cfg.model_kwargs).to(device)
    disc = PatchGANDiscriminator(**(cfg.d_kwargs or {})).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=cfg.lr, betas=(0.5, 0.999))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.num_iters, eta_min=cfg.lr_min)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=cfg.num_iters, eta_min=cfg.lr_min)
    use_amp = cfg.amp and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_amp)
    lam = float(cfg.lambda_adv)

    step, best_psnr = 0, float("-inf")
    last_pt = out_dir / "last.pt"
    if resume:
        if not last_pt.exists():
            raise FileNotFoundError(f"--resume given but {last_pt} does not exist")
        step, extra = load_checkpoint(
            last_pt,
            {"model": model, "disc": disc, "opt": opt, "opt_d": opt_d, "sched": sched,
             "sched_d": sched_d, "scaler": scaler, "scaler_d": scaler_d},
        )
        best_psnr = float(extra.get("best_psnr", best_psnr))
    else:
        load_checkpoint(Path(cfg.init_from), {"model": model})  # generator weights only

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
    # R1: validate on the val patch cache (never the SIDD test blocks).
    val_ds = PatchDataset(cfg.val_dir, crop=patch_side(cfg.val_dir), augment=False)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    def state() -> dict:
        return {
            "model": model.state_dict(),
            "disc": disc.state_dict(),
            "opt": opt.state_dict(),
            "opt_d": opt_d.state_dict(),
            "sched": sched.state_dict(),
            "sched_d": sched_d.state_dict(),
            "scaler": scaler.state_dict(),
            "scaler_d": scaler_d.state_dict(),
            "best_psnr": best_psnr,
        }

    log_path = out_dir / "log.csv"
    new_log = not (resume and log_path.exists())
    log_f = open(log_path, "w" if new_log else "a", newline="", encoding="utf-8")
    log = csv.writer(log_f)
    if new_log:
        log.writerow(LOG_COLUMNS)

    last_loss_g = last_loss_d = float("nan")
    last_ckpt_t = time.monotonic()
    ac = device.split(":")[0]
    model.train()
    disc.train()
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

            # (1) D step: real = gt, fake = G(noisy).detach()
            with torch.autocast(device_type=ac, enabled=use_amp):
                fake = model(noisy)
                loss_d = d_hinge_loss(disc(gt).float(), disc(fake.detach()).float())
            _check_finite(step + 1, loss_d=float(loss_d.item()))
            opt_d.zero_grad(set_to_none=True)
            scaler_d.scale(loss_d).backward()
            scaler_d.step(opt_d)
            scaler_d.update()

            # (2) G step with D frozen: L1 + lambda_adv * hinge
            disc.requires_grad_(False)
            try:
                with torch.autocast(device_type=ac, enabled=use_amp):
                    loss_l1 = torch.nn.functional.l1_loss(fake.float(), gt)
                    loss_adv = g_hinge_loss(disc(fake).float())
                    loss_g = loss_l1 + lam * loss_adv
                _check_finite(step + 1, loss_l1=float(loss_l1.item()), loss_adv=float(loss_adv.item()),
                              loss_g=float(loss_g.item()))
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss_g).backward()
                scaler.step(opt)
                scaler.update()
            finally:
                disc.requires_grad_(True)

            sched.step()
            sched_d.step()
            step += 1
            last_loss_g, last_loss_d = float(loss_g.item()), float(loss_d.item())
            sec = time.perf_counter() - t0

            val = float("nan")
            stop = wall_time_up(start_t, max_hours)
            if step % cfg.val_every == 0 or step == cfg.num_iters or stop:
                val = validate(model, val_loader, device)
                if math.isfinite(val) and val > best_psnr:
                    best_psnr = val
                    save_checkpoint(out_dir / "best.pt", step, {"model": model.state_dict(), "best_psnr": best_psnr})
                save_checkpoint(out_dir / f"step_{step}.pt", step, {"model": model.state_dict(), "val_psnr": val})
            log.writerow([step, float(loss_l1.item()), float(loss_adv.item()), last_loss_d,
                          "" if math.isnan(val) else val, sec])
            log_f.flush()

            if time.monotonic() - last_ckpt_t >= cfg.ckpt_every_min * 60:
                save_checkpoint(last_pt, step, state())
                last_ckpt_t = time.monotonic()
            if stop:
                break
    finally:
        log_f.close()

    save_checkpoint(last_pt, step, state())
    return {"step": step, "best_psnr": best_psnr, "last_loss_g": last_loss_g, "last_loss_d": last_loss_d}

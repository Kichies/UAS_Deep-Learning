"""Atomic checkpoint save / load."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch


def save_checkpoint(path: Path, step: int, state: dict[str, Any]) -> None:
    """Write `{"step": step, **state}` to `path` atomically (tmp file + os.replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"step": step, **state}, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path, objects: dict[str, Any]) -> tuple[int, dict]:
    """Load state into every object in `objects` whose key is in the checkpoint.

    A GradScaler whose enabled state does not match the saved one (empty state saved on CPU) is skipped.

    Returns `(step, extra)` where `extra` holds all remaining keys (e.g. best_psnr).
    """
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    for key, obj in objects.items():
        if key in ckpt:
            if isinstance(obj, torch.amp.GradScaler) and (not ckpt[key]) == obj.is_enabled():
                continue  # CPU-saved (empty) vs enabled scaler, or the reverse: keep the fresh scaler
            obj.load_state_dict(ckpt[key])
    extra = {k: v for k, v in ckpt.items() if k != "step" and k not in objects}
    return int(ckpt["step"]), extra

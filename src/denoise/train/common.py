"""Helpers shared by the supervised and GAN training loops."""
from __future__ import annotations

import time
from pathlib import Path


def prepare_out_dir(out_dir: Path, resume: bool, overwrite: bool) -> None:
    """Create `out_dir` and protect earlier runs.

    A fresh run (no `resume`) in a directory that already has last.pt raises FileExistsError
    unless `overwrite` is set; `overwrite` deletes last.pt, best.pt, step_*.pt and log.csv.
    """
    out_dir = Path(out_dir)
    last_pt = out_dir / "last.pt"
    if not resume and last_pt.exists():
        if not overwrite:
            raise FileExistsError(
                f"{last_pt} already exists: pass --resume to continue that run or --overwrite to delete it"
            )
    if overwrite and not resume:
        for pattern in ("last.pt", "best.pt", "step_*.pt", "log.csv"):
            for f in out_dir.glob(pattern):
                f.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)


def wall_time_up(start: float, max_hours: float | None) -> bool:
    """True once `max_hours` of wall time (time.monotonic() clock) have passed since `start`."""
    return max_hours is not None and time.monotonic() - start >= max_hours * 3600

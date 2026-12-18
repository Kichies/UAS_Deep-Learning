"""Train a model from a YAML config.

    python scripts/train.py --config configs/b_nafnet.yaml [--resume] [--max-steps N] [--max-hours H] [--overwrite]

Configs with `init_from` set (model C) are dispatched to the GAN fine-tuning loop.
"""
from __future__ import annotations

import argparse
import json

from denoise.config import load_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true", help="continue from out_dir/last.pt")
    ap.add_argument("--max-steps", type=int, default=None, help="cap on the absolute step counter")
    ap.add_argument("--max-hours", type=float, default=None, help="stop after this much wall time, then save")
    ap.add_argument("--overwrite", action="store_true", help="delete an existing run in out_dir first")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if cfg.init_from:
        from denoise.train.gan import train_gan  # Task 8

        result = train_gan(cfg, resume=args.resume, max_steps=args.max_steps, device=args.device,
                               max_hours=args.max_hours, overwrite=args.overwrite)
    else:
        from denoise.train.supervised import train_supervised

        result = train_supervised(cfg, resume=args.resume, max_steps=args.max_steps, device=args.device,
                               max_hours=args.max_hours, overwrite=args.overwrite)
    print(json.dumps(result))


if __name__ == "__main__":
    main()

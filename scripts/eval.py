"""Evaluate one model on one test set and append a row to the results CSV.

    # real model (config gives the architecture, --ckpt the weights)
    python scripts/eval.py --config configs/b_nafnet.yaml --ckpt runs/b_nafnet/best.pt \
        --val-noisy ValidationNoisyBlocksSrgb.mat --val-gt ValidationGtBlocksSrgb.mat \
        --out results/results.csv
    # identity baseline on the held-out low-light test cache
    python scripts/eval.py --model noisy --patch-dir data/patches/test_lowlight --out results/results.csv
"""
from __future__ import annotations

import argparse
import json

from denoise.evaluate import run_eval


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["noisy"], default=None, help="'noisy' = identity baseline row")
    ap.add_argument("--config", help="training YAML (model name + model_kwargs)")
    ap.add_argument("--ckpt", help="checkpoint with a 'model' state_dict")
    ap.add_argument("--label", help="value of the 'model' column (default: config name or 'noisy')")
    ap.add_argument("--val-noisy", help="SIDD validation noisy blocks .mat (test set)")
    ap.add_argument("--val-gt", help="SIDD validation GT blocks .mat (test set)")
    ap.add_argument("--patch-dir", help="patch cache dir with noisy/ and gt/ (e.g. data/patches/test_lowlight)")
    ap.add_argument("--out", default="results/results.csv")
    ap.add_argument("--no-lpips", action="store_true", help="skip LPIPS (default: computed)")
    ap.add_argument("--device", default="cpu", help="device for the metric pass; timing is always CPU")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    row = run_eval(
        out=args.out, model=args.model, config=args.config, ckpt=args.ckpt, label=args.label,
        val_noisy=args.val_noisy, val_gt=args.val_gt, patch_dir=args.patch_dir,
        use_lpips=not args.no_lpips, device=args.device, batch_size=args.batch_size,
    )
    print(json.dumps(row))


if __name__ == "__main__":
    main()

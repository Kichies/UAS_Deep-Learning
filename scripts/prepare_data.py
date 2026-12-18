"""Build train / val / test / test_lowlight patch caches from SIDD-Small (sRGB).

    python scripts/prepare_data.py --sidd-root <.../SIDD_Small_sRGB_Only/Data> --out data/patches \
        --val-frac 0.1 --test-frac 0.2
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from denoise.data.patches import build_patch_cache
from denoise.data.sidd import find_pairs, split_by_scene

CACHES = ("train", "val", "test", "test_lowlight")


def prepare(
    sidd_root: str | Path,
    out: str | Path,
    val_frac: float = 0.1,
    test_frac: float = 0.2,
    seed: int = 42,
    size: int = 256,
    stride: int = 256,
    overwrite: bool = False,
) -> dict[str, int]:
    """Write out/{train,val,test,test_lowlight} caches and out/split.json; return patch counts.

    Scenes are split in three disjoint groups: the test group first (`test_frac`), then val
    (`val_frac`, of the remainder), the rest is train. `val` is used for model selection;
    `test` holds all test-group pairs and `test_lowlight` those with brightness "L".
    An empty `test_lowlight` is a ValueError. A non-empty `out` is refused unless its
    split.json has identical arguments (a re-run) or `overwrite` is set (deletes the old caches).
    """
    out = Path(out)
    args = {
        "sidd_root": str(sidd_root), "val_frac": val_frac, "test_frac": test_frac,
        "seed": seed, "size": size, "stride": stride,
    }
    pairs = find_pairs(sidd_root)
    if not pairs:
        raise SystemExit(f"no NOISY/GT sRGB pairs found under {sidd_root}")
    rest, test = split_by_scene(pairs, val_frac=test_frac, seed=seed)
    train, val = split_by_scene(rest, val_frac=val_frac, seed=seed)
    test_low = [p for p in test if p.brightness == "L"]
    if not test_low:
        raise ValueError(
            "the test scene group has no low-light (brightness L) pairs; "
            "change --seed or --test-frac so that it contains at least one"
        )

    split_path = out / "split.json"
    if overwrite:
        for name in CACHES:
            shutil.rmtree(out / name, ignore_errors=True)
        split_path.unlink(missing_ok=True)
    elif out.exists() and any(out.iterdir()):
        old = json.loads(split_path.read_text()).get("args") if split_path.is_file() else None
        if old != args:
            raise FileExistsError(
                f"{out} is not empty and was not built with the same arguments; "
                "use an empty --out or pass --overwrite to rebuild it"
            )

    groups = {"train": train, "val": val, "test": test}
    split = {
        "args": args,
        "scenes": {k: sorted({p.scene for p in v}) for k, v in groups.items()},
        "counts": {},
    }
    out.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(split, indent=2))

    counts = {k: build_patch_cache(v, out / k, size, stride) for k, v in groups.items()}
    counts["test_lowlight"] = build_patch_cache(test_low, out / "test_lowlight", size, stride)
    split["counts"] = counts
    split["scenes"]["test_lowlight"] = sorted({p.scene for p in test_low})
    split_path.write_text(json.dumps(split, indent=2))
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sidd-root", required=True, help="SIDD_Small_sRGB_Only/Data (scene folders are direct children)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--stride", type=int, default=256)
    ap.add_argument("--overwrite", action="store_true", help="delete existing caches in --out first")
    a = ap.parse_args()
    counts = prepare(a.sidd_root, a.out, a.val_frac, a.test_frac, a.seed, a.size, a.stride, a.overwrite)
    scenes = json.loads((Path(a.out) / "split.json").read_text())["scenes"]
    for name, n in counts.items():
        print(f"{name}: {n} patch pairs, scenes {scenes[name]}")


if __name__ == "__main__":
    main()

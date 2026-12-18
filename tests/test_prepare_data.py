import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_data import prepare  # noqa: E402

FOLDERS = [  # scenes 1..5, two brightness classes
    "0001_001_S6_00100_00060_3200_L",
    "0002_002_S6_00400_00060_3200_N",
    "0003_003_GP_00800_00350_5500_L",
    "0004_004_IP_01600_00350_5500_N",
    "0005_005_IP_01600_00350_5500_L",
    "0006_006_IP_01600_00350_5500_N",
]
KW = dict(val_frac=0.2, test_frac=0.4, seed=42, size=128, stride=128)


def _make_root(root: Path, folders):
    for i, name in enumerate(folders):
        f = root / name
        f.mkdir(parents=True)
        scene = name.split("_")[1]
        for kind in ("NOISY", "GT"):
            arr = np.random.default_rng(i).integers(0, 256, (256, 256, 3), dtype=np.uint8)
            Image.fromarray(arr).save(f / f"{kind}_SRGB_{scene}.PNG")


def _prep(tmp_path):
    root = tmp_path / "sidd"
    _make_root(root, FOLDERS)
    return root, tmp_path / "out"


def test_prepare_three_way_split_and_caches(tmp_path):
    root, out = _prep(tmp_path)
    counts = prepare(root, out, **KW)
    split = json.loads((out / "split.json").read_text())
    sc = split["scenes"]
    assert set(sc) == {"train", "val", "test", "test_lowlight"}
    assert not set(sc["train"]) & set(sc["val"])
    assert not set(sc["train"]) & set(sc["test"])
    assert not set(sc["val"]) & set(sc["test"])
    assert sorted(sc["train"] + sc["val"] + sc["test"]) == [1, 2, 3, 4, 5, 6]
    assert split["args"]["test_frac"] == 0.4 and split["counts"] == counts
    for k in ("train", "val", "test"):
        assert counts[k] == 4 * len(sc[k])
        assert len(list((out / k / "noisy").iterdir())) == counts[k]
    assert set(sc["test_lowlight"]) <= {1, 3, 5} and set(sc["test_lowlight"]) <= set(sc["test"])
    assert counts["test_lowlight"] == 4 * len(sc["test_lowlight"]) > 0
    for f in (out / "test_lowlight" / "noisy").iterdir():
        assert "_L_" in f.name


def test_prepare_raises_when_no_lowlight_in_test_group(tmp_path):
    root = tmp_path / "sidd"
    _make_root(root, [f.replace("_L", "_N") for f in FOLDERS])
    with pytest.raises(ValueError, match="--seed"):
        prepare(root, tmp_path / "out", **KW)
    assert not (tmp_path / "out").exists()


def test_prepare_refuses_non_empty_out_with_other_args(tmp_path):
    root, out = _prep(tmp_path)
    prepare(root, out, **KW)
    with pytest.raises(FileExistsError, match="--overwrite"):
        prepare(root, out, **{**KW, "val_frac": 0.3})
    stray = tmp_path / "stray"
    stray.mkdir()
    (stray / "x.txt").write_text("x")
    with pytest.raises(FileExistsError):
        prepare(root, stray, **KW)


def test_prepare_rerun_with_same_args_is_allowed(tmp_path):
    root, out = _prep(tmp_path)
    c1 = prepare(root, out, **KW)
    assert prepare(root, out, **KW) == c1


def test_prepare_overwrite_deletes_old_caches(tmp_path):
    root, out = _prep(tmp_path)
    prepare(root, out, **KW)
    (out / "train" / "noisy" / "stale.png").write_bytes(b"x")
    prepare(root, out, **{**KW, "val_frac": 0.3}, overwrite=True)
    assert not (out / "train" / "noisy" / "stale.png").exists()
    assert json.loads((out / "split.json").read_text())["args"]["val_frac"] == 0.3


def test_prepare_raises_when_no_pairs(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit):
        prepare(tmp_path / "empty", tmp_path / "out")

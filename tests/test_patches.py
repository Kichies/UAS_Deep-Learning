import numpy as np
from PIL import Image

from denoise.data.patches import build_patch_cache


def test_patch_count_and_shape(tmp_path, pair_600x520):
    out = tmp_path / "cache"
    n = build_patch_cache([pair_600x520], out, size=256, stride=256)
    assert n == 4  # 2 rows x 2 cols, remainder dropped
    files = sorted((out / "noisy").iterdir())
    assert len(files) == 4
    assert Image.open(files[0]).size == (256, 256)
    assert sorted(f.name for f in files) == sorted(f.name for f in (out / "gt").iterdir())


def test_cache_is_rerunnable(tmp_path, pair_600x520):
    out = tmp_path / "cache"
    build_patch_cache([pair_600x520], out)
    build_patch_cache([pair_600x520], out)
    assert len(list((out / "gt").iterdir())) == 4
    assert len(list((out / "noisy").iterdir())) == 4


def test_noisy_and_gt_patches_come_from_same_location(tmp_path, pair_600x520):
    out = tmp_path / "cache"
    build_patch_cache([pair_600x520], out)
    name = "0001_001_S6_00100_00060_3200_L_256_256.png"
    for sub, src in (("noisy", pair_600x520.noisy), ("gt", pair_600x520.gt)):
        got = np.asarray(Image.open(out / sub / name))
        want = np.asarray(Image.open(src))[256:512, 256:512]
        assert np.array_equal(got, want)


def test_small_stride_gives_overlap(tmp_path, pair_600x520):
    n = build_patch_cache([pair_600x520], tmp_path / "c", size=256, stride=128)
    assert n == 3 * 3  # y and x each in {0, 128, 256}


def test_atomic_writes_leave_no_temp_files(tmp_path, pair_600x520):
    out = tmp_path / "cache"
    build_patch_cache([pair_600x520], out)
    build_patch_cache([pair_600x520], out)
    for sub in ("noisy", "gt"):
        names = [f.name for f in (out / sub).iterdir()]
        assert len(names) == 4 and all(n.endswith(".png") and not n.startswith(".") for n in names)

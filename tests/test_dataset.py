import re
import pytest
import torch

from denoise.data.dataset import PatchDataset, ValBlocksDataset


def test_dataset_pairs_stay_aligned(patch_dir_where_noisy_equals_gt):
    ds = PatchDataset(patch_dir_where_noisy_equals_gt, crop=128, augment=True)
    for i in range(10):
        n, g = ds[i % len(ds)]
        assert n.shape == (3, 128, 128) and torch.equal(n, g)
        assert n.dtype == torch.float32
        assert 0.0 <= n.min() and n.max() <= 1.0


def test_augment_false_is_deterministic_center_crop(patch_dir_where_noisy_equals_gt):
    ds = PatchDataset(patch_dir_where_noisy_equals_gt, crop=128, augment=False)
    a, _ = ds[0]
    b, _ = ds[0]
    assert a.shape == (3, 128, 128) and torch.equal(a, b)
    full = PatchDataset(patch_dir_where_noisy_equals_gt, crop=256, augment=False)[0][0]
    assert torch.equal(a, full[:, 64:192, 64:192])


def test_len_matches_files(patch_dir_where_noisy_equals_gt):
    assert len(PatchDataset(patch_dir_where_noisy_equals_gt)) == 3


def test_crop_larger_than_patch_raises(patch_dir_where_noisy_equals_gt):
    ds = PatchDataset(patch_dir_where_noisy_equals_gt, crop=512)
    with pytest.raises(ValueError):
        ds[0]


def test_val_blocks_shape(tiny_mat_files):
    ds = ValBlocksDataset(*tiny_mat_files)
    assert len(ds) == 6
    n, g = ds[0]
    assert n.shape == (3, 256, 256) and g.shape == (3, 256, 256)
    assert n.dtype == torch.float32 and 0.0 <= n.min() and n.max() <= 1.0


def test_val_blocks_missing_key_lists_available_keys(tmp_path):
    import numpy as np
    from scipy.io import savemat

    p = tmp_path / "bad.mat"
    savemat(p, {"WrongKey": np.zeros((1, 1, 256, 256, 3), dtype=np.uint8)})
    with pytest.raises(KeyError, match="WrongKey"):
        ValBlocksDataset(str(p), str(p))


def test_stray_files_and_unpaired_pngs_are_ignored(patch_dir_where_noisy_equals_gt):
    from pathlib import Path

    from denoise.train.supervised import patch_side

    root = Path(patch_dir_where_noisy_equals_gt)
    (root / "noisy" / ".DS_Store").write_bytes(b"junk")
    (root / "gt" / ".DS_Store").write_bytes(b"junk")
    (root / "noisy" / "orphan.png").write_bytes(b"not needed")  # no matching gt file
    ds = PatchDataset(str(root), crop=128, augment=False)
    assert len(ds) == 3 and all(n.endswith(".png") and n != "orphan.png" for n in ds.names)
    assert patch_side(str(root)) == 256
    (root / "noisy" / "0000.png").write_bytes(b"x")  # sorts first, still has no gt
    assert patch_side(str(root)) == 256


def test_empty_cache_raises_with_directory(tmp_path):
    (tmp_path / "noisy").mkdir()
    (tmp_path / "gt").mkdir()
    (tmp_path / "noisy" / ".DS_Store").write_bytes(b"junk")
    with pytest.raises(ValueError, match=re.escape(str(tmp_path))):
        PatchDataset(str(tmp_path))

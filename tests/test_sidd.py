from denoise.data.sidd import find_pairs, split_by_scene


def test_find_pairs_parses_metadata(fake_sidd):
    pairs = find_pairs(fake_sidd)
    assert len(pairs) == 6
    assert pairs[0].scene == 1 and pairs[0].phone == "S6" and pairs[0].iso == 100 and pairs[0].brightness == "L"
    assert pairs[0].noisy.name.startswith("NOISY_SRGB") and pairs[0].gt.name.startswith("GT_SRGB")


def test_folder_without_gt_is_skipped(fake_sidd):
    folder = fake_sidd / "0099_010_IP_00800_00100_5500_N"
    folder.mkdir()
    (folder / "NOISY_SRGB_010.PNG").touch()
    pairs = find_pairs(fake_sidd)
    assert len(pairs) == 6
    assert all(p.scene != 10 for p in pairs)


def test_split_has_no_scene_overlap(fake_sidd):
    tr, va = split_by_scene(find_pairs(fake_sidd), val_frac=0.34, seed=42)
    assert {p.scene for p in tr}.isdisjoint({p.scene for p in va})
    assert len(tr) + len(va) == 6 and len(va) > 0


def test_split_is_deterministic(fake_sidd):
    assert split_by_scene(find_pairs(fake_sidd), 0.34, 42) == split_by_scene(find_pairs(fake_sidd), 0.34, 42)

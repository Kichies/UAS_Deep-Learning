import pytest

_FAKE_SIDD_FOLDERS = [
    "0001_001_S6_00100_00060_3200_L",
    "0002_001_S6_00400_00060_3200_N",
    "0003_002_GP_00800_00350_5500_N",
    "0004_002_GP_01600_00350_5500_H",
    "0005_003_IP_03200_00100_4400_L",
    "0006_003_IP_00100_00100_4400_H",
]


@pytest.fixture
def fake_sidd(tmp_path):
    """SIDD-Small-like tree: 6 folders over scenes 1-3, each with empty NOISY/GT files."""
    for name in _FAKE_SIDD_FOLDERS:
        folder = tmp_path / name
        folder.mkdir()
        scene = name.split("_")[1]
        (folder / f"NOISY_SRGB_{scene}.PNG").touch()
        (folder / f"GT_SRGB_{scene}.PNG").touch()
    return tmp_path


def _write_png(path, size_hw, seed):
    import numpy as np
    from PIL import Image

    h, w = size_hw
    arr = np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)


@pytest.fixture
def pair_600x520(tmp_path):
    """One real 600 (H) x 520 (W) noisy/GT PNG pair (distinct content)."""
    from denoise.data.sidd import Pair

    folder = tmp_path / "src" / "0001_001_S6_00100_00060_3200_L"
    folder.mkdir(parents=True)
    _write_png(folder / "NOISY_SRGB_010.PNG", (600, 520), seed=1)
    _write_png(folder / "GT_SRGB_010.PNG", (600, 520), seed=2)
    return Pair(folder / "NOISY_SRGB_010.PNG", folder / "GT_SRGB_010.PNG", 1, "S6", 100, "L")


@pytest.fixture
def patch_dir_where_noisy_equals_gt(tmp_path):
    """Patch cache with 3 identical noisy/gt 256x256 PNGs (alignment checks)."""
    import numpy as np
    from PIL import Image

    root = tmp_path / "patches"
    for sub in ("noisy", "gt"):
        (root / sub).mkdir(parents=True)
    for i in range(3):
        arr = np.random.default_rng(i).integers(0, 256, (256, 256, 3), dtype=np.uint8)
        for sub in ("noisy", "gt"):
            Image.fromarray(arr).save(root / sub / f"p{i}_0_0.png")
    return str(root)


@pytest.fixture
def tiny_mat_files(tmp_path):
    """SIDD-validation-like .mat files with shape (2, 3, 256, 256, 3) uint8."""
    import numpy as np
    from scipy.io import savemat

    rng = np.random.default_rng(0)
    paths = []
    for key, name in (
        ("ValidationNoisyBlocksSrgb", "noisy.mat"),
        ("ValidationGtBlocksSrgb", "gt.mat"),
    ):
        arr = rng.integers(0, 256, (2, 3, 256, 256, 3), dtype=np.uint8)
        savemat(tmp_path / name, {key: arr})
        paths.append(str(tmp_path / name))
    return tuple(paths)


def _write_noisy_gt_cache(root, n, size, seed):
    """Synthetic patch cache where noisy = clip(gt + gaussian noise), so noisy != gt."""
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(seed)
    for sub in ("noisy", "gt"):
        (root / sub).mkdir(parents=True)
    for i in range(n):
        gt = rng.uniform(0.2, 0.8, (size, size, 3))
        noisy = np.clip(gt + rng.normal(0.0, 0.1, gt.shape), 0.0, 1.0)
        for sub, arr in (("gt", gt), ("noisy", noisy)):
            Image.fromarray((arr * 255).round().astype(np.uint8)).save(root / sub / f"p{i}_0_0.png")


@pytest.fixture
def tiny_cfg(tmp_path):
    """Tiny CPU TrainConfig: DnCNN depth 3 / width 8, 64x64 synthetic caches with real noise."""
    from denoise.config import TrainConfig

    _write_noisy_gt_cache(tmp_path / "train", n=6, size=64, seed=0)
    _write_noisy_gt_cache(tmp_path / "val", n=3, size=64, seed=1)
    return TrainConfig(
        name="tiny",
        model="dncnn",
        model_kwargs={"depth": 3, "width": 8},
        patch_dir=str(tmp_path / "train"),
        val_dir=str(tmp_path / "val"),
        out_dir=str(tmp_path / "out"),
        patch_size=32,
        batch_size=2,
        num_iters=100,
        lr=1e-2,
        amp=False,
        val_every=5,
        ckpt_every_min=1000.0,
        num_workers=0,
    )


@pytest.fixture
def tiny_gan_cfg(tiny_cfg, tmp_path):
    """Tiny GAN config whose init_from is a 2-step tiny supervised run's last.pt."""
    from dataclasses import replace

    from denoise.train.supervised import train_supervised

    b_cfg = replace(tiny_cfg, name="tiny_b", out_dir=str(tmp_path / "b_run"))
    train_supervised(b_cfg, max_steps=2, device="cpu")
    return replace(
        tiny_cfg,
        name="tiny_gan",
        out_dir=str(tmp_path / "gan_run"),
        lr=1e-4,
        init_from=str(tmp_path / "b_run" / "last.pt"),
        lambda_adv=1e-3,
        d_kwargs={"base": 8, "n_layers": 3},
    )


@pytest.fixture
def clean_loader(patch_dir_where_noisy_equals_gt):
    """DataLoader over pairs where noisy == gt (a perfect denoiser scores inf PSNR, SSIM 1)."""
    from torch.utils.data import DataLoader

    from denoise.data.dataset import PatchDataset

    ds = PatchDataset(patch_dir_where_noisy_equals_gt, crop=256, augment=False)
    return DataLoader(ds, batch_size=2, shuffle=False)

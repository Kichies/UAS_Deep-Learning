import pytest
import torch

from denoise.metrics import LpipsMetric, psnr, ssim


def test_psnr_known_value():
    t = torch.full((1, 3, 8, 8), 0.5)
    assert psnr(t + 0.1, t).item() == pytest.approx(20.0, abs=1e-4)  # MSE 0.01


def test_psnr_identical_is_inf():
    t = torch.rand(2, 3, 8, 8)
    assert torch.isinf(psnr(t, t)).all()


def test_ssim_identical_is_one():
    t = torch.rand(1, 3, 32, 32)
    assert ssim(t, t).item() == pytest.approx(1.0, abs=1e-5)


@pytest.mark.slow  # downloads AlexNet weights
def test_lpips_identical_near_zero():
    t = torch.rand(1, 3, 64, 64)
    assert LpipsMetric()(t, t).item() < 1e-3

import pytest
import torch

from denoise.models.nafnet_lite import NAFNetLite
from denoise.models.registry import build_model, count_params


def test_param_budget():
    assert 2_000_000 <= count_params(NAFNetLite()) <= 3_000_000


def test_param_count_matches_design():
    assert count_params(NAFNetLite()) == 2_459_123


@pytest.mark.parametrize("h,w", [(128, 128), (125, 97), (16, 16), (33, 260), (5, 7)])
def test_odd_sizes_keep_shape(h, w):
    x = torch.rand(1, 3, h, w)
    assert NAFNetLite()(x).shape == x.shape


def test_registry_builds_nafnet():
    assert isinstance(build_model("nafnet_lite"), NAFNetLite)


def test_global_residual_and_gradients():
    m = NAFNetLite(width=8, enc_blocks=[1, 1], middle_blocks=1, dec_blocks=[1, 1])
    x = torch.rand(1, 3, 32, 32)
    y = m(x)
    y.mean().backward()
    assert all(p.grad is not None for p in m.parameters())

import pytest
import torch

from denoise.models.dncnn import DnCNN
from denoise.models.registry import build_model, count_params


def test_dncnn_shape_preserved():
    m = DnCNN()
    x = torch.rand(2, 3, 50, 37)
    assert m(x).shape == x.shape


def test_dncnn_param_count():
    assert count_params(DnCNN()) == 558_400


def test_registry_unknown_name():
    with pytest.raises(ValueError):
        build_model("unet9000")

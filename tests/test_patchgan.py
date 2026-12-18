import torch

from denoise.losses import d_hinge_loss, g_hinge_loss
from denoise.models.patchgan import PatchGANDiscriminator


def test_patchgan_output_shape():
    assert PatchGANDiscriminator()(torch.rand(2, 3, 128, 128)).shape == (2, 1, 14, 14)


def test_patchgan_tiny_patch_shape():
    d = PatchGANDiscriminator(base=8, n_layers=3)
    assert d(torch.rand(1, 3, 32, 32)).shape == (1, 1, 2, 2)


def test_hinge_losses():
    big = torch.full((4, 1, 2, 2), 5.0)
    assert d_hinge_loss(big, -big).item() == 0.0
    assert g_hinge_loss(big).item() == -5.0

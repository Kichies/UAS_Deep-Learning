"""PatchGAN discriminator (pix2pix layout), unconditional."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils import spectral_norm


class PatchGANDiscriminator(nn.Module):
    """conv4x4 s2 (no norm) + LeakyReLU, (n_layers-1) x conv4x4 s2 doubling channels (cap 512),
    conv4x4 s1, conv4x4 s1 -> 1 channel. Output is a grid of patch logits (14x14 for 128x128, defaults)."""

    def __init__(self, in_ch: int = 3, base: int = 64, n_layers: int = 3, use_spectral_norm: bool = True) -> None:
        super().__init__()
        sn = spectral_norm if use_spectral_norm else (lambda m: m)

        def block(cin: int, cout: int, stride: int) -> list[nn.Module]:
            return [sn(nn.Conv2d(cin, cout, 4, stride, 1)), nn.LeakyReLU(0.2, inplace=True)]

        layers: list[nn.Module] = block(in_ch, base, 2)
        ch = base
        for _ in range(n_layers - 1):
            nxt = min(ch * 2, 512)
            layers += block(ch, nxt, 2)
            ch = nxt
        nxt = min(ch * 2, 512)
        layers += block(ch, nxt, 1)
        layers.append(sn(nn.Conv2d(nxt, 1, 4, 1, 1)))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

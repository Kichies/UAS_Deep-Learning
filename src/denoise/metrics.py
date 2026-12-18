"""Image-quality metrics. Inputs are float tensors in [0, 1], shape (B, 3, H, W)."""

import warnings

import torch
from torch import Tensor
from torchmetrics.functional.image import structural_similarity_index_measure


def psnr(pred: Tensor, target: Tensor) -> Tensor:
    """Per-image PSNR in dB, shape (B,). Prediction is clamped to [0, 1]."""
    mse = ((pred.clamp(0.0, 1.0) - target) ** 2).flatten(1).mean(dim=1)
    return 10.0 * torch.log10(1.0 / mse)


def ssim(pred: Tensor, target: Tensor) -> Tensor:
    """Per-image SSIM, shape (B,), with data_range=1.0."""
    return structural_similarity_index_measure(
        pred, target, data_range=1.0, reduction="none"
    )


class LpipsMetric:
    """Per-image LPIPS (AlexNet), shape (B,). Maps [0, 1] inputs to [-1, 1] internally."""

    def __init__(self, device: str = "cpu"):
        import lpips

        self.device = device
        with warnings.catch_warnings():
            # lpips uses torchvision's deprecated `pretrained=` argument internally.
            warnings.simplefilter("ignore", UserWarning)
            self._net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    @torch.inference_mode()
    def __call__(self, pred: Tensor, target: Tensor) -> Tensor:
        pred = pred.to(self.device).clamp(0.0, 1.0) * 2.0 - 1.0
        target = target.to(self.device) * 2.0 - 1.0
        return self._net(pred, target).flatten(1).mean(dim=1)

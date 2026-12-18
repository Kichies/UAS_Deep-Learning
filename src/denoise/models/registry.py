"""Model registry: build models by name."""
from torch import nn


def build_model(name: str, **kwargs) -> nn.Module:
    if name == "dncnn":
        from denoise.models.dncnn import DnCNN

        return DnCNN(**kwargs)
    if name == "nafnet_lite":
        from denoise.models.nafnet_lite import NAFNetLite

        return NAFNetLite(**kwargs)
    raise ValueError(f"Unknown model name: {name!r}")


def count_params(m: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

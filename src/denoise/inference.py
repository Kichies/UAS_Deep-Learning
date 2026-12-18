"""CPU inference helpers: checkpoint loading, image conversion and tiled denoising."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

from denoise.models.registry import build_model


def load_for_inference(ckpt: str, model_name: str, model_kwargs: dict) -> nn.Module:
    """Build `model_name`, load the "model" state_dict from `ckpt` and return it on CPU in eval mode."""
    path = Path(ckpt)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    model = build_model(model_name, **model_kwargs)
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state["model"])
    return model.cpu().eval()


def to_rgb_uint8(img: Image.Image) -> np.ndarray:
    """Convert any PIL image (RGB, RGBA (alpha dropped), L, P, CMYK, 16-bit, ...) to (H, W, 3) uint8.

    The EXIF orientation tag is applied first, so phone photos come out upright.
    """
    img = ImageOps.exif_transpose(img)
    if img.mode in ("I;16", "I;16L", "I;16B", "I;16N", "I"):
        arr = np.asarray(img).astype(np.float64)
        # 16-bit data spans 0-65535; plain "I" (32-bit) is read as 16-bit unless it is 8-bit-ranged.
        scale = 255.0 / 65535.0 if arr.max() > 255 or img.mode != "I" else 1.0
        gray = np.clip(np.round(arr * scale), 0, 255).astype(np.uint8)
        return np.repeat(gray[..., None], 3, axis=2)
    return np.asarray(img.convert("RGB"), dtype=np.uint8).copy()


def _starts(size: int, tile: int, stride: int) -> list[int]:
    """Tile start offsets covering [0, size); the last tile is clamped to the image border."""
    if size <= tile:
        return [0]
    starts = list(range(0, size - tile, stride))
    starts.append(size - tile)
    return starts


def _ramp(length: int, overlap: int) -> np.ndarray:
    """1-D weights rising linearly over `overlap` pixels at both ends; strictly positive."""
    w = np.ones(length, dtype=np.float32)
    n = min(overlap, length // 2)
    if n > 0:
        up = (np.arange(n, dtype=np.float32) + 1.0) / (n + 1.0)
        w[:n] = up
        w[length - n:] = np.minimum(w[length - n:], up[::-1])
    return w


@torch.inference_mode()
def denoise_tiled(model: nn.Module, img: np.ndarray, tile: int = 256, overlap: int = 32) -> tuple[np.ndarray, float]:
    """Denoise an (H, W, 3) uint8 image tile by tile; returns (uint8 same shape, model elapsed ms).

    Tiles overlap by `overlap` pixels and are blended with a separable linear ramp; weights are
    normalised per pixel, so an identity model reconstructs the input exactly. Border tiles are
    clamped to the image. Images no larger than `tile` in a dimension use one tile in it.
    """
    if overlap >= tile:
        raise ValueError("overlap must be smaller than tile")
    model.eval()
    h, w = img.shape[:2]
    src = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255.0)
    acc = np.zeros((3, h, w), dtype=np.float32)
    wsum = np.zeros((h, w), dtype=np.float32)
    stride = tile - overlap
    model_s = 0.0
    for y in _starts(h, tile, stride):
        th = min(tile, h - y)
        for x in _starts(w, tile, stride):
            tw = min(tile, w - x)
            patch = src[:, y:y + th, x:x + tw].unsqueeze(0)
            t0 = time.perf_counter()
            out = model(patch)
            model_s += time.perf_counter() - t0
            weight = np.outer(_ramp(th, overlap), _ramp(tw, overlap))
            acc[:, y:y + th, x:x + tw] += out[0].clamp(0, 1).numpy() * weight
            wsum[y:y + th, x:x + tw] += weight
    result = (acc / wsum) * 255.0
    return np.clip(np.rint(result), 0, 255).astype(np.uint8).transpose(1, 2, 0), model_s * 1000.0

import os
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from torch import nn

from denoise.inference import denoise_tiled, load_for_inference, to_rgb_uint8
from denoise.models.nafnet_lite import NAFNetLite
from denoise.models.registry import build_model

APP = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")
TINY = {"width": 8, "enc_blocks": [1, 1, 1, 1], "middle_blocks": 1, "dec_blocks": [1, 1, 1, 1]}


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P", "CMYK"])
def test_to_rgb_uint8_modes(mode):
    a = to_rgb_uint8(Image.new(mode, (40, 30)))
    assert a.shape == (30, 40, 3) and a.dtype == np.uint8


def test_to_rgb_uint8_16bit():
    a = to_rgb_uint8(Image.fromarray(np.full((10, 12), 65535, np.uint16)))
    assert a.dtype == np.uint8 and a.max() == 255 and a.shape == (10, 12, 3)


def test_to_rgb_uint8_16bit_scales_midrange():
    a = to_rgb_uint8(Image.fromarray(np.full((4, 4), 32768, np.uint16)))
    assert a.min() == a.max() == 128


def test_tiled_matches_untiled_for_identity():
    img = np.random.randint(0, 256, (300, 410, 3), np.uint8)
    out, ms = denoise_tiled(nn.Identity(), img, tile=128, overlap=32)
    assert out.shape == img.shape and np.abs(out.astype(int) - img).max() <= 1 and ms > 0


@pytest.mark.parametrize("shape", [(128, 128), (129, 130), (257, 100), (100, 300)])
def test_tiled_identity_edge_shapes(shape):
    img = np.random.randint(0, 256, (*shape, 3), np.uint8)
    out, _ = denoise_tiled(nn.Identity(), img, tile=128, overlap=32)
    assert np.array_equal(out, img)


def test_small_image_single_pass():
    img = np.zeros((50, 60, 3), np.uint8)
    assert denoise_tiled(NAFNetLite(), img)[0].shape == (50, 60, 3)


def test_denoise_tiled_sets_eval_mode():
    m = nn.Sequential(nn.Dropout(0.5)).train()
    img = np.full((20, 20, 3), 100, np.uint8)
    out, _ = denoise_tiled(m, img)
    assert not m.training and np.array_equal(out, img)


def _tiny_ckpt(path):
    model = build_model("nafnet_lite", **TINY)
    torch.save({"model": model.state_dict(), "step": 1}, path)
    return model


def test_load_for_inference_roundtrip(tmp_path):
    ref = _tiny_ckpt(tmp_path / "m.pt")
    m = load_for_inference(str(tmp_path / "m.pt"), "nafnet_lite", TINY)
    x = torch.rand(1, 3, 32, 32)
    assert not m.training
    with torch.inference_mode():
        assert torch.allclose(m(x), ref.eval()(x))


def test_load_for_inference_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_for_inference(str(tmp_path / "nope.pt"), "nafnet_lite", TINY)


def _app_with_config(tmp_path, monkeypatch, ckpt):
    from streamlit.testing.v1 import AppTest

    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump({"ckpt": str(ckpt), "model_name": "nafnet_lite", "model_kwargs": TINY}))
    monkeypatch.setenv("DENOISE_APP_CONFIG", str(cfg))
    return AppTest.from_file(APP, default_timeout=60).run()


def test_app_missing_checkpoint_shows_error(tmp_path, monkeypatch):
    at = _app_with_config(tmp_path, monkeypatch, tmp_path / "missing.pt")
    assert not at.exception
    assert len(at.error) == 1 and "Checkpoint not found" in at.error[0].value
    assert not at.caption  # stopped before loading any model


def test_app_with_checkpoint_shows_title_and_caption(tmp_path, monkeypatch):
    _tiny_ckpt(tmp_path / "ok.pt")
    at = _app_with_config(tmp_path, monkeypatch, tmp_path / "ok.pt")
    assert not at.exception and not at.error
    assert at.title[0].value == "Lightweight Deep Learning for Low-Light Smartphone Image Denoising"
    assert "nafnet_lite" in at.caption[0].value and "running on CPU" in at.caption[0].value


def test_to_rgb_uint8_applies_exif_orientation():
    img = Image.new("RGB", (40, 30), (0, 0, 0))
    img.putpixel((0, 0), (255, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6  # stored rotated: display needs a 90 degree clockwise turn
    img.info["exif"] = exif.tobytes()
    import io

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=100, exif=exif.tobytes())
    buf.seek(0)
    a = to_rgb_uint8(Image.open(buf))
    assert a.shape == (40, 30, 3)  # width/height swapped by the transpose

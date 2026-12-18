import pytest

from denoise.config import load_config


def test_load_config_b():
    cfg = load_config("configs/b_nafnet.yaml")
    assert cfg.model == "nafnet_lite"
    assert cfg.patch_size == 128 and cfg.batch_size == 16
    assert cfg.lr == 1e-3 and cfg.seed == 42


def test_a_and_b_share_training_settings():
    a, b = load_config("configs/a_dncnn.yaml"), load_config("configs/b_nafnet.yaml")
    for f in ("patch_dir", "patch_size", "batch_size", "num_iters", "lr", "lr_min", "seed"):
        assert getattr(a, f) == getattr(b, f), f


def test_c_config_has_gan_fields():
    c = load_config("configs/c_gan.yaml")
    assert c.lambda_adv == 1e-3 and c.lr == 1e-4 and c.init_from


def test_unknown_key_rejected(tmp_path):
    p = tmp_path / "x.yaml"
    p.write_text("name: x\nmodel: dncnn\nbogus: 1\n")
    with pytest.raises(TypeError):
        load_config(str(p))

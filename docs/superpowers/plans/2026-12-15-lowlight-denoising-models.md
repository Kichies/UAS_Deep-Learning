# Low-Light Denoising Models (A/B/C) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Code, train and compare three sRGB denoisers on SIDD — A: DnCNN baseline, B: NAFNet-lite generator (2–3 M params, L1), C: B + PatchGAN adversarial loss — then measure PSNR/SSIM/LPIPS/params/CPU time and demo the best model in Streamlit.

**Architecture:** One installable package `denoise` (data, models, metrics, training loops, evaluation, timing, inference) driven by YAML configs and thin CLI scripts, so the same code runs locally (tests, CPU) and in Kaggle GPU notebooks (training). A and B share one supervised loop; C has its own GAN loop that initialises its generator from B's checkpoint. The Streamlit app only imports the inference module.

**Tech Stack:** Python ≥3.10, PyTorch (use the version preinstalled on Kaggle, do not pin), torchmetrics (SSIM), `lpips` (AlexNet), numpy, pandas, Pillow, scipy (`loadmat`), PyYAML, pytest, Streamlit.

**Spec:** Pitch deck "Lightweight Deep Learning for Low-Light Smartphone Image Denoising" (slides 3–6) + training plan for weeks 13–14 agreed in chat on 2026-12-15.

## Global Constraints

- Dataset: SIDD **sRGB only** (SIDD-Small for training, SIDD Validation blocks for test). No other data.
- Model B and C generator: **2,000,000 ≤ params ≤ 3,000,000**. DnCNN: depth 17, width 64 (≈0.56 M params).
- A and B must use identical: training patches, patch size **128**, batch **16**, `num_iters`, seed **42**, optimiser AdamW (lr **1e-3**, betas (0.9, 0.999), weight decay 0), cosine decay to **1e-6**, L1 loss.
- C: generator init from B's best checkpoint; L1 + λ_adv·adversarial, λ_adv = **1e-3**; lr **1e-4** for G and D, Adam betas (0.5, 0.999); hinge loss; PatchGAN 3 layers with spectral norm.
- Images inside the code are float32 tensors in **[0, 1]**, shape `(B, 3, H, W)`, RGB. Metrics use `data_range=1.0`.
- Split by **scene number**, never by patch (no scene appears in both train and val).
- Checkpoint at least every **30 minutes** of wall time; every training run must be resumable with `--resume`.
- CPU timing protocol: batch 1, input **256×256**, `torch.set_num_threads(4)`, **10** warm-up runs, **median of 50** runs, `torch.inference_mode()`, report CPU model string.
- Code, names, docs in English. No secrets or Kaggle tokens in the repo.

## Review Focus

1. **Odd image sizes into NAFNet-lite** (e.g. 125×97 or a phone photo 4032×3024): output must have exactly the input shape → test in Task 6.
2. **Uploads that are not plain RGB** (RGBA PNG, greyscale, 16-bit) in the demo: convert to 8-bit RGB, never crash → test in Task 10.
3. **Large phone photos on CPU**: denoise by tiles with overlap; tiled result must match the untiled result on a small image → test in Task 10.
4. **Kaggle session killed mid-run**: resume restores step, model, optimiser, scheduler and (for C) discriminator state → tests in Tasks 7 and 8.
5. **GAN collapse / exploding loss**: non-finite loss must stop the run with a clear error instead of saving a broken checkpoint → test in Task 8.

---

## File Structure

```
pyproject.toml
configs/a_dncnn.yaml  configs/b_nafnet.yaml  configs/c_gan.yaml
src/denoise/
  config.py            TrainConfig dataclass + load_config
  data/sidd.py         Pair, find_pairs, split_by_scene
  data/patches.py      build_patch_cache
  data/dataset.py      PatchDataset, ValBlocksDataset
  models/dncnn.py      DnCNN
  models/nafnet_lite.py NAFNetLite
  models/patchgan.py   PatchGANDiscriminator
  models/registry.py   build_model, count_params
  metrics.py           psnr, ssim, LpipsMetric
  losses.py            d_hinge_loss, g_hinge_loss
  train/checkpoint.py  save_checkpoint, load_checkpoint
  train/supervised.py  train_supervised
  train/gan.py         train_gan
  evaluate.py          evaluate, append_result
  timing.py            cpu_inference_time
  inference.py         load_for_inference, to_rgb_uint8, denoise_tiled
scripts/prepare_data.py  scripts/train.py  scripts/eval.py
app/streamlit_app.py
tests/ (one test file per module above)
README.md               setup + Kaggle runbook + results table
```

---

### Task 1: Package scaffold and config

**Files:**
- Create: `pyproject.toml`, `src/denoise/__init__.py`, `src/denoise/config.py`, `configs/a_dncnn.yaml`, `configs/b_nafnet.yaml`, `configs/c_gan.yaml`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `TrainConfig` dataclass with fields `name: str`, `model: str` (`"dncnn" | "nafnet_lite"`), `model_kwargs: dict`, `patch_dir: str`, `val_dir: str`, `out_dir: str`, `patch_size: int = 128`, `batch_size: int = 16`, `num_iters: int`, `lr: float`, `lr_min: float = 1e-6`, `seed: int = 42`, `amp: bool = True`, `val_every: int = 2000`, `ckpt_every_min: float = 30.0`, `num_workers: int = 2`, GAN-only (default `None`): `init_from: str | None`, `lambda_adv: float | None`, `d_kwargs: dict | None`. `load_config(path: str) -> TrainConfig`.

- [ ] **Step 1: Write the failing tests**

```python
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
    p = tmp_path / "x.yaml"; p.write_text("name: x\nmodel: dncnn\nbogus: 1\n")
    with pytest.raises(TypeError): load_config(str(p))
```

- [ ] **Step 2: Run** `pytest tests/test_config.py -v` → FAIL (`ModuleNotFoundError: denoise`)
- [ ] **Step 3: Implement** `pyproject.toml` (src layout, `pip install -e .`, dependencies listed in Tech Stack except torch), `config.py`, and the three YAMLs. YAML values: A `model_kwargs: {depth: 17, width: 64}`; B `model_kwargs: {width: 16, enc_blocks: [1,1,2,4], middle_blocks: 3, dec_blocks: [1,1,1,1]}`; C same `model_kwargs` as B, `init_from: runs/b_nafnet/best.pt`, `d_kwargs: {base: 64, n_layers: 3}`. `num_iters: 100000` placeholder in A and B — overwritten after the pilot (Task 7 Step 7).
- [ ] **Step 4: Run** `pytest tests/test_config.py -v` → PASS
- [ ] **Step 5: Commit** `git commit -m "feat: package scaffold and training configs"`

---

### Task 2: SIDD pair discovery and scene split

**Files:**
- Create: `src/denoise/data/__init__.py`, `src/denoise/data/sidd.py`
- Test: `tests/test_sidd.py`

**Interfaces:**
- Produces: `@dataclass(frozen=True) Pair(noisy: Path, gt: Path, scene: int, phone: str, iso: int, brightness: str)`; `find_pairs(root: str | Path) -> list[Pair]` (sorted by folder name); `split_by_scene(pairs: list[Pair], val_frac: float = 0.1, seed: int = 42) -> tuple[list[Pair], list[Pair]]`.
- SIDD-Small folder name format: `<instance>_<scene>_<phone>_<iso>_<shutter>_<temp>_<brightness>`, e.g. `0001_001_S6_00100_00060_3200_L`; files `NOISY_SRGB_*.PNG` and `GT_SRGB_*.PNG` in that folder.

- [ ] **Step 1: Write the failing tests** (build fake folders with empty files in `tmp_path`)

```python
def test_find_pairs_parses_metadata(fake_sidd):
    pairs = find_pairs(fake_sidd)
    assert len(pairs) == 6
    assert pairs[0].scene == 1 and pairs[0].phone == "S6" and pairs[0].iso == 100 and pairs[0].brightness == "L"

def test_folder_without_gt_is_skipped(fake_sidd):
    (fake_sidd / "0099_010_IP_00800_00100_5500_N" / "NOISY_SRGB_010.PNG").parent.mkdir()
    ...  # only NOISY file created
    assert all(p.scene != 10 for p in find_pairs(fake_sidd))

def test_split_has_no_scene_overlap(fake_sidd):
    tr, va = split_by_scene(find_pairs(fake_sidd), val_frac=0.34, seed=42)
    assert {p.scene for p in tr}.isdisjoint({p.scene for p in va})
    assert len(tr) + len(va) == 6 and len(va) > 0

def test_split_is_deterministic(fake_sidd):
    assert split_by_scene(find_pairs(fake_sidd), 0.34, 42) == split_by_scene(find_pairs(fake_sidd), 0.34, 42)
```

- [ ] **Step 2: Run** `pytest tests/test_sidd.py -v` → FAIL
- [ ] **Step 3: Implement** `find_pairs`, `split_by_scene` in `sidd.py`. Split picks whole scenes with `random.Random(seed)` until ≥ `val_frac` of pairs are in val.
- [ ] **Step 4: Run** → PASS
- [ ] **Step 5: Commit** `git commit -m "feat: SIDD pair discovery and scene-level split"`

---

### Task 3: Patch cache and datasets

**Files:**
- Create: `src/denoise/data/patches.py`, `src/denoise/data/dataset.py`, `scripts/prepare_data.py`
- Test: `tests/test_patches.py`, `tests/test_dataset.py`, `tests/conftest.py` (shared fixtures: `fake_sidd`, `pair_600x520`, `patch_dir_where_noisy_equals_gt`, `tiny_mat_files`, `tiny_cfg`, `tiny_gan_cfg`, `clean_loader` — later tasks add theirs here)

**Interfaces:**
- Consumes: `Pair`, `find_pairs`, `split_by_scene` (Task 2).
- Produces:
  - `build_patch_cache(pairs: list[Pair], out_dir: Path, size: int = 256, stride: int = 256) -> int` — writes `out_dir/{noisy,gt}/<folder>_<y>_<x>.png`, returns number of patch pairs; skips patches that already exist (re-runnable).
  - `PatchDataset(patch_dir: str, crop: int = 128, augment: bool = True)` → `__getitem__` returns `(noisy, gt)` float32 tensors `(3, crop, crop)` in [0,1]; same random crop + same 8-way flip/rot90 applied to both.
  - `ValBlocksDataset(noisy_mat: str, gt_mat: str)` → loads `ValidationNoisyBlocksSrgb.mat` / `ValidationGtBlocksSrgb.mat` (keys `ValidationNoisyBlocksSrgb`, `ValidationGtBlocksSrgb`, shape `(40, 32, 256, 256, 3)` uint8) → 1280 items of `(3, 256, 256)` in [0,1].
  - CLI: `python scripts/prepare_data.py --sidd-root <dir> --out <dir> --val-frac 0.1` → writes `out/train` and `out/val` caches + `out/split.json` (scene ids per split).

- [ ] **Step 1: Write the failing tests**

```python
def test_patch_count_and_shape(tmp_path, pair_600x520):      # synthetic PNGs via Pillow
    n = build_patch_cache([pair_600x520], tmp_path, size=256, stride=256)
    assert n == 4                                               # 2 rows × 2 cols, remainder dropped
    assert Image.open(next((tmp_path/"noisy").iterdir())).size == (256, 256)

def test_cache_is_rerunnable(tmp_path, pair_600x520):
    build_patch_cache([pair_600x520], tmp_path); build_patch_cache([pair_600x520], tmp_path)
    assert len(list((tmp_path/"gt").iterdir())) == 4

def test_dataset_pairs_stay_aligned(patch_dir_where_noisy_equals_gt):
    ds = PatchDataset(patch_dir_where_noisy_equals_gt, crop=128, augment=True)
    for i in range(10):
        n, g = ds[i % len(ds)]
        assert n.shape == (3, 128, 128) and torch.equal(n, g)
        assert 0.0 <= n.min() and n.max() <= 1.0

def test_val_blocks_shape(tiny_mat_files):                     # (2,3,256,256,3) uint8 via scipy.io.savemat
    ds = ValBlocksDataset(*tiny_mat_files)
    assert len(ds) == 6 and ds[0][0].shape == (3, 256, 256)
```

- [ ] **Step 2: Run** `pytest tests/test_patches.py tests/test_dataset.py -v` → FAIL
- [ ] **Step 3: Implement** the three files. Before writing `ValBlocksDataset`, open the real `.mat` once with `scipy.io.loadmat` and confirm the key names and shape above; if they differ, use the real ones and note it in README.
- [ ] **Step 4: Run** → PASS
- [ ] **Step 5: Commit** `git commit -m "feat: patch cache and train/val datasets"`

---

### Task 4: Metrics

**Files:**
- Create: `src/denoise/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Produces: `psnr(pred: Tensor, target: Tensor) -> Tensor` (per-image dB, shape `(B,)`, clamps pred to [0,1]); `ssim(pred, target) -> Tensor` (per-image, `(B,)`, torchmetrics, `data_range=1.0`); `class LpipsMetric: __init__(device="cpu")`, `__call__(pred, target) -> Tensor` `(B,)` (AlexNet, maps [0,1]→[-1,1] internally).

- [ ] **Step 1: Write the failing tests**

```python
def test_psnr_known_value():
    t = torch.full((1, 3, 8, 8), 0.5)
    assert psnr(t + 0.1, t).item() == pytest.approx(20.0, abs=1e-4)   # MSE 0.01

def test_psnr_identical_is_inf():
    t = torch.rand(2, 3, 8, 8); assert torch.isinf(psnr(t, t)).all()

def test_ssim_identical_is_one():
    t = torch.rand(1, 3, 32, 32); assert ssim(t, t).item() == pytest.approx(1.0, abs=1e-5)

@pytest.mark.slow   # downloads AlexNet weights
def test_lpips_identical_near_zero():
    t = torch.rand(1, 3, 64, 64); assert LpipsMetric()(t, t).item() < 1e-3
```

- [ ] **Step 2: Run** `pytest tests/test_metrics.py -v -m "not slow"` → FAIL
- [ ] **Step 3: Implement** `metrics.py`.
- [ ] **Step 4: Run** `pytest tests/test_metrics.py -v` → PASS
- [ ] **Step 5: Commit** `git commit -m "feat: PSNR, SSIM, LPIPS metrics"`

---

### Task 5: DnCNN and model registry

**Files:**
- Create: `src/denoise/models/__init__.py`, `src/denoise/models/dncnn.py`, `src/denoise/models/registry.py`
- Test: `tests/test_dncnn.py`

**Interfaces:**
- Produces: `DnCNN(in_ch: int = 3, depth: int = 17, width: int = 64)`; `forward(x) -> x - noise_pred` (residual learning). `build_model(name: str, **kwargs) -> nn.Module` (`"dncnn"`, `"nafnet_lite"`; unknown name → `ValueError`). `count_params(m: nn.Module) -> int` (trainable only).
- Layers: conv3×3+ReLU, then (depth−2)× [conv3×3 bias=False + BatchNorm + ReLU], then conv3×3 → 3 channels.

- [ ] **Step 1: Write the failing tests**

```python
def test_dncnn_shape_preserved():
    m = DnCNN(); x = torch.rand(2, 3, 50, 37)
    assert m(x).shape == x.shape

def test_dncnn_param_count():
    assert count_params(DnCNN()) == 558_400

def test_registry_unknown_name():
    with pytest.raises(ValueError): build_model("unet9000")
```

- [ ] **Step 2: Run** `pytest tests/test_dncnn.py -v` → FAIL
- [ ] **Step 3: Implement** `dncnn.py`, `registry.py` (register `nafnet_lite` lazily so Task 6 only adds an import).
- [ ] **Step 4: Run** → PASS
- [ ] **Step 5: Commit** `git commit -m "feat: DnCNN baseline and model registry"`

---

### Task 6: NAFNet-lite generator (Model B)

**Files:**
- Create: `src/denoise/models/nafnet_lite.py`
- Modify: `src/denoise/models/registry.py` (register `"nafnet_lite"`)
- Test: `tests/test_nafnet_lite.py`

**Interfaces:**
- Produces: `NAFNetLite(width: int = 16, enc_blocks: list[int] = [1,1,2,4], middle_blocks: int = 3, dec_blocks: list[int] = [1,1,1,1])`; `forward(x) -> Tensor` same shape as `x`, global residual (`out = x + net(x)`).
- Structure follows NAFNet (Chen et al., 2022): intro conv3×3 3→w; per level `enc_blocks[i]` NAFBlocks then downsample conv2×2 stride 2 (c→2c); middle blocks; per level upsample conv1×1 (c→2c, no bias) + PixelShuffle(2), add skip, `dec_blocks[i]` NAFBlocks; ending conv3×3 w→3. NAFBlock: LayerNorm2d → conv1×1 (c→2c) → depthwise 3×3 → SimpleGate → SCA (global avg-pool + conv1×1) → conv1×1 → residual with learnable β; then LayerNorm2d → conv1×1 (c→2c) → SimpleGate → conv1×1 → residual with learnable γ.
- Pad input reflectively to a multiple of `2 ** len(enc_blocks)` (=16) and crop back.
- Expected params with the defaults: **2,459,123** (computed analytically from the structure above).

- [ ] **Step 1: Write the failing tests**

```python
def test_param_budget():
    assert 2_000_000 <= count_params(NAFNetLite()) <= 3_000_000

def test_param_count_matches_design():
    assert count_params(NAFNetLite()) == 2_459_123

@pytest.mark.parametrize("h,w", [(128, 128), (125, 97), (16, 16), (33, 260)])
def test_odd_sizes_keep_shape(h, w):                       # Review Focus #1
    x = torch.rand(1, 3, h, w); assert NAFNetLite()(x).shape == x.shape

def test_registry_builds_nafnet():
    assert isinstance(build_model("nafnet_lite"), NAFNetLite)
```

- [ ] **Step 2: Run** `pytest tests/test_nafnet_lite.py -v` → FAIL
- [ ] **Step 3: Implement** `nafnet_lite.py`. If `test_param_count_matches_design` fails by a small amount because of a structural detail (e.g. LayerNorm2d params), keep the structure above, update the expected number, and keep the 2–3 M budget test.
- [ ] **Step 4: Run** → PASS
- [ ] **Step 5: Commit** `git commit -m "feat: NAFNet-lite generator within 2-3M params"`

---

### Task 7: Checkpointing and supervised training (trains A and B)

**Files:**
- Create: `src/denoise/train/__init__.py`, `src/denoise/train/checkpoint.py`, `src/denoise/train/supervised.py`, `scripts/train.py`, `README.md`
- Test: `tests/test_checkpoint.py`, `tests/test_supervised.py`

**Interfaces:**
- Consumes: `TrainConfig`, `load_config` (T1); `PatchDataset`, `ValBlocksDataset` (T3); `psnr` (T4); `build_model` (T5/T6).
- Produces:
  - `save_checkpoint(path: Path, step: int, state: dict[str, Any]) -> None` — writes to `path.tmp` then `os.replace` (atomic). `state` holds `state_dict()`s keyed by name (`"model"`, `"opt"`, `"sched"`, `"scaler"`, optionally `"disc"`, `"opt_d"`) plus `"best_psnr"`.
  - `load_checkpoint(path: Path, objects: dict[str, Any]) -> tuple[int, dict]` — loads every key present in `objects`, returns `(step, extra)`.
  - `train_supervised(cfg: TrainConfig, resume: bool = False, max_steps: int | None = None, device: str | None = None) -> dict` → returns `{"step": int, "best_psnr": float, "last_loss": float}`. Writes `out_dir/last.pt` (time-based, every `ckpt_every_min`), `out_dir/best.pt` (best val PSNR), `out_dir/log.csv` (`step,loss,lr,val_psnr,sec_per_iter`).
  - CLI: `python scripts/train.py --config configs/b_nafnet.yaml [--resume] [--max-steps N]` (dispatches to `train_gan` when `cfg.init_from` is set — Task 8).

- [ ] **Step 1: Write the failing tests** (use a tiny config: DnCNN depth 3 width 8, patch 32, batch 2, fake patch dir from Task 3 fixtures, CPU)

```python
def test_checkpoint_roundtrip(tmp_path):
    m = nn.Linear(2, 2); opt = torch.optim.AdamW(m.parameters()); opt.step()
    save_checkpoint(tmp_path/"c.pt", 7, {"model": m.state_dict(), "opt": opt.state_dict(), "best_psnr": 30.0})
    m2 = nn.Linear(2, 2); opt2 = torch.optim.AdamW(m2.parameters())
    step, extra = load_checkpoint(tmp_path/"c.pt", {"model": m2, "opt": opt2})
    assert step == 7 and extra["best_psnr"] == 30.0 and torch.equal(m.weight, m2.weight)

def test_loss_decreases_on_tiny_run(tiny_cfg):
    out = train_supervised(tiny_cfg, max_steps=60, device="cpu")
    log = pd.read_csv(Path(tiny_cfg.out_dir)/"log.csv")
    assert log.loss.iloc[-5:].mean() < log.loss.iloc[:5].mean()

def test_resume_continues_step_counter(tiny_cfg):          # Review Focus #4
    train_supervised(tiny_cfg, max_steps=10, device="cpu")
    out = train_supervised(tiny_cfg, resume=True, max_steps=15, device="cpu")
    assert out["step"] == 15
    assert (Path(tiny_cfg.out_dir)/"last.pt").exists()

def test_same_seed_same_first_loss(tiny_cfg, tmp_path):
    a = train_supervised(tiny_cfg, max_steps=1, device="cpu")["last_loss"]
    b = train_supervised(replace(tiny_cfg, out_dir=str(tmp_path/"b")), max_steps=1, device="cpu")["last_loss"]
    assert a == pytest.approx(b)
```

- [ ] **Step 2: Run** `pytest tests/test_checkpoint.py tests/test_supervised.py -v` → FAIL
- [ ] **Step 3: Implement** `checkpoint.py`, `supervised.py`, `scripts/train.py`. Loop: seed everything, AdamW + `CosineAnnealingLR(T_max=num_iters, eta_min=lr_min)`, `torch.autocast` + `GradScaler` when `amp` and CUDA, L1 loss, validation PSNR on `ValBlocksDataset` subset of the val split every `val_every` steps, save on time and at the end.
- [ ] **Step 4: Run** → PASS
- [ ] **Step 5: Write README Kaggle runbook**: attach patch cache + repo as Kaggle datasets, `pip install -e /kaggle/input/<repo>`, run with "Save Version" (batch mode, not interactive), output dir `/kaggle/working/runs/<name>`, resume by attaching previous version's output as input and passing `--resume`.
- [ ] **Step 6: Commit** `git commit -m "feat: resumable supervised training loop for A and B"`
- [ ] **Step 7: Pilot on Kaggle GPU (manual)**: `python scripts/train.py --config configs/a_dncnn.yaml --max-steps 500` and the same for B. Read `sec_per_iter` from `log.csv`. Set `num_iters` for **both** A and B YAMLs to `floor(budget_hours × 3600 / max(sec_per_iter_A, sec_per_iter_B))`, round down to a multiple of `val_every`. Commit `chore: set num_iters from pilot`.

---

### Task 8: PatchGAN, hinge losses, GAN training (Model C)

**Files:**
- Create: `src/denoise/models/patchgan.py`, `src/denoise/losses.py`, `src/denoise/train/gan.py`
- Modify: `src/denoise/models/registry.py` (no change needed if D is built directly), `scripts/train.py` (dispatch)
- Test: `tests/test_patchgan.py`, `tests/test_gan.py`

**Interfaces:**
- Consumes: `save_checkpoint`, `load_checkpoint` (T7); `build_model` (T5/T6); datasets (T3); `psnr` (T4).
- Produces:
  - `PatchGANDiscriminator(in_ch: int = 3, base: int = 64, n_layers: int = 3, use_spectral_norm: bool = True)` — pix2pix layout: conv4×4 s2 (no norm) + LeakyReLU(0.2); (n_layers−1)× conv4×4 s2 doubling channels (cap 512); conv4×4 s1; conv4×4 s1 → 1 channel. Unconditional (input is the image only).
  - `d_hinge_loss(real_logits: Tensor, fake_logits: Tensor) -> Tensor` = `relu(1−real).mean() + relu(1+fake).mean()`; `g_hinge_loss(fake_logits: Tensor) -> Tensor` = `−fake.mean()`.
  - `train_gan(cfg: TrainConfig, resume: bool = False, max_steps: int | None = None, device: str | None = None) -> dict` → `{"step", "best_psnr", "last_loss_g", "last_loss_d"}`; log columns `step,loss_l1,loss_adv,loss_d,val_psnr,sec_per_iter`. Raises `FloatingPointError("non-finite loss at step N")` before saving when any loss is NaN/inf.
  - Generator init: load `cfg.init_from` model weights only (fresh optimisers) unless `resume`.

- [ ] **Step 1: Write the failing tests**

```python
def test_patchgan_output_shape():
    assert PatchGANDiscriminator()(torch.rand(2, 3, 128, 128)).shape == (2, 1, 14, 14)

def test_hinge_losses():
    big = torch.full((4, 1, 2, 2), 5.0)
    assert d_hinge_loss(big, -big).item() == 0.0
    assert g_hinge_loss(big).item() == -5.0

def test_gan_step_updates_both_nets(tiny_gan_cfg):          # init_from = checkpoint from a 2-step tiny B run
    out = train_gan(tiny_gan_cfg, max_steps=3, device="cpu")
    assert out["step"] == 3 and math.isfinite(out["last_loss_g"]) and math.isfinite(out["last_loss_d"])

def test_gan_starts_from_b_weights(tiny_gan_cfg):
    g = load_generator_from(tiny_gan_cfg.init_from)        # helper in test: build_model + load "model"
    train_gan(tiny_gan_cfg, max_steps=0, device="cpu")
    g0 = load_generator_from(Path(tiny_gan_cfg.out_dir)/"last.pt")
    assert all(torch.equal(a, b) for a, b in zip(g.state_dict().values(), g0.state_dict().values()))

def test_resume_restores_discriminator(tiny_gan_cfg):      # Review Focus #4
    train_gan(tiny_gan_cfg, max_steps=2, device="cpu")
    assert "disc" in torch.load(Path(tiny_gan_cfg.out_dir)/"last.pt")
    assert train_gan(tiny_gan_cfg, resume=True, max_steps=4, device="cpu")["step"] == 4

def test_nan_loss_stops_run(tiny_gan_cfg, monkeypatch):     # Review Focus #5
    monkeypatch.setattr("denoise.train.gan.g_hinge_loss", lambda f: torch.tensor(float("nan")))
    with pytest.raises(FloatingPointError): train_gan(tiny_gan_cfg, max_steps=2, device="cpu")
```

- [ ] **Step 2: Run** `pytest tests/test_patchgan.py tests/test_gan.py -v` → FAIL
- [ ] **Step 3: Implement** `patchgan.py`, `losses.py`, `gan.py`. One iteration: (1) D step on `real=gt`, `fake=G(noisy).detach()`; (2) G step with `loss = L1(G(noisy), gt) + lambda_adv * g_hinge_loss(D(G(noisy)))`, D params frozen (`requires_grad_(False)`) during the G step. AMP same as Task 7. `best.pt` chosen by val PSNR; also save `step_<N>.pt` every `val_every` steps so a lower-PSNR/better-LPIPS checkpoint can be picked in Task 9.
- [ ] **Step 4: Run** → PASS
- [ ] **Step 5: Commit** `git commit -m "feat: PatchGAN fine-tuning loop for model C"`

---

### Task 9: Evaluation, CPU timing, results table

**Files:**
- Create: `src/denoise/evaluate.py`, `src/denoise/timing.py`, `scripts/eval.py`
- Test: `tests/test_evaluate.py`, `tests/test_timing.py`

**Interfaces:**
- Consumes: `psnr`, `ssim`, `LpipsMetric` (T4); `ValBlocksDataset` (T3); `build_model`, `count_params` (T5/T6); checkpoints (T7/T8).
- Produces:
  - `evaluate(model: nn.Module, loader: DataLoader, device: str, lpips: LpipsMetric | None) -> dict[str, float]` → `{"psnr", "ssim", "lpips"}` (means over all images; `lpips` key omitted when `None`).
  - `cpu_inference_time(model: nn.Module, size: tuple[int, int] = (256, 256), threads: int = 4, warmup: int = 10, runs: int = 50) -> dict` → `{"median_ms", "p90_ms", "threads", "cpu"}`; restores the previous `torch.get_num_threads()` on exit; `cpu` from `platform.processor()` or `/proc/cpuinfo` model name.
  - `RESULT_COLUMNS: list[str] = ["model","checkpoint","params","psnr","ssim","lpips","median_ms","p90_ms","threads","cpu"]`; `append_result(csv_path: Path, row: dict) -> None` (writes header on first write, columns in that order).
  - CLI: `python scripts/eval.py --model {noisy,dncnn,nafnet_lite} --ckpt <path> --val-noisy <mat> --val-gt <mat> --out results/results.csv`. `--model noisy` evaluates `nn.Identity()` (the "Input noisy" row, params 0, timing skipped).

- [ ] **Step 1: Write the failing tests**

```python
def test_identity_on_clean_pairs_is_perfect(clean_loader):     # noisy == gt
    r = evaluate(nn.Identity(), clean_loader, "cpu", lpips=None)
    assert math.isinf(r["psnr"]) and r["ssim"] == pytest.approx(1.0, abs=1e-5)

def test_timing_keys_and_thread_restore():
    before = torch.get_num_threads()
    r = cpu_inference_time(DnCNN(depth=3, width=8), size=(32, 32), threads=1, warmup=1, runs=3)
    assert set(r) == {"median_ms", "p90_ms", "threads", "cpu"} and r["median_ms"] > 0
    assert torch.get_num_threads() == before

def test_append_result_writes_header_once(tmp_path):
    p = tmp_path/"r.csv"; row = dict.fromkeys(RESULT_COLUMNS, 0)
    append_result(p, row); append_result(p, row)
    assert p.read_text().count("model,checkpoint") == 1
```

- [ ] **Step 2: Run** `pytest tests/test_evaluate.py tests/test_timing.py -v` → FAIL
- [ ] **Step 3: Implement** the three files. Note: `psnr` returns `inf` for identical images; `evaluate` averages finite values normally and returns `inf` only if every image is identical.
- [ ] **Step 4: Run** → PASS
- [ ] **Step 5: Run full evaluation (manual, Kaggle CPU or local)**: rows for `noisy`, A `best.pt`, B `best.pt`, C `best.pt` and C's best-LPIPS `step_<N>.pt`; timing on one fixed machine for all rows. Apply the C kill criterion and write the verdict under the table in README: *C is reported as failed if PSNR(C) < PSNR(B) − 1.0 dB and LPIPS(C) ≥ LPIPS(B), or if visual crops show textures absent from GT.*
- [ ] **Step 6: Commit** `git commit -m "feat: evaluation, CPU timing and results table"`

---

### Task 10: Inference with tiling and Streamlit demo

**Files:**
- Create: `src/denoise/inference.py`, `app/streamlit_app.py`
- Test: `tests/test_inference.py`

**Interfaces:**
- Consumes: `build_model` (T5/T6), checkpoint format (T7).
- Produces:
  - `load_for_inference(ckpt: str, model_name: str, model_kwargs: dict) -> nn.Module` (CPU, eval mode).
  - `to_rgb_uint8(img: PIL.Image.Image) -> np.ndarray` — any mode (RGBA, L, I;16, P) → `(H, W, 3)` uint8.
  - `denoise_tiled(model: nn.Module, img: np.ndarray, tile: int = 256, overlap: int = 32) -> tuple[np.ndarray, float]` → `(denoised uint8 same shape, elapsed_ms)`; tiles blended with a linear ramp in the overlap; images smaller than `tile` go through in one pass.
  - App: upload → `to_rgb_uint8` → `denoise_tiled` with the model chosen in Task 9 → side-by-side original/denoised, a 256×256 centre crop zoom of both, and elapsed time. Checkpoint path and model name read from `app/config.yaml`; uploads are not saved to disk.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P"])
def test_to_rgb_uint8_modes(mode):                               # Review Focus #2
    a = to_rgb_uint8(Image.new(mode, (40, 30)))
    assert a.shape == (30, 40, 3) and a.dtype == np.uint8

def test_to_rgb_uint8_16bit():
    a = to_rgb_uint8(Image.fromarray(np.full((10, 12), 65535, np.uint16)))
    assert a.dtype == np.uint8 and a.max() == 255

def test_tiled_matches_untiled_for_identity():                   # Review Focus #3
    img = np.random.randint(0, 256, (300, 410, 3), np.uint8)
    out, ms = denoise_tiled(nn.Identity(), img, tile=128, overlap=32)
    assert out.shape == img.shape and np.abs(out.astype(int) - img).max() <= 1 and ms > 0

def test_small_image_single_pass():
    img = np.zeros((50, 60, 3), np.uint8)
    assert denoise_tiled(NAFNetLite(), img)[0].shape == (50, 60, 3)
```

- [ ] **Step 2: Run** `pytest tests/test_inference.py -v` → FAIL
- [ ] **Step 3: Implement** `inference.py` and `app/streamlit_app.py`.
- [ ] **Step 4: Run** `pytest -v -m "not slow"` (full suite) → PASS; then `streamlit run app/streamlit_app.py`, upload one SIDD noisy image and one 4032×3024 phone photo, confirm both render and show a time.
- [ ] **Step 5: Commit** `git commit -m "feat: tiled CPU inference and Streamlit demo"`

---

## Week mapping

| Week | Tasks | Output |
|---|---|---|
| 13 | 1–7 (+ start 8 once B's val PSNR plateaus) | Model A & B checkpoints, source code |
| 14 | 8–10 | Model C, results table, Streamlit demo |

"""Demo Streamlit (CPU): unggah foto low-light yang noisy, bandingkan hasil denoising model A/B/C.

Jalankan:  streamlit run app/streamlit_app.py
Checkpoint dibaca otomatis dari ./runs/ (a_dncnn/best.pt, b_nafnet/best.pt, c_gan/step_6000.pt).
"""
import io
import os
from pathlib import Path

import lpips
import numpy as np
import pandas as pd
import streamlit as st
import torch
import yaml
from PIL import Image, ImageDraw
from torchmetrics.functional.image import structural_similarity_index_measure as tm_ssim

from denoise.inference import denoise_tiled, load_for_inference, to_rgb_uint8
from denoise.models.registry import count_params

st.set_page_config(page_title="Denoising foto low-light", page_icon="🌙", layout="wide")

ROOT = Path(__file__).resolve().parent.parent
RESULTS_CSV = ROOT / "results" / "results.csv"

# Daftar model A, B, C mengacu ke config & checkpoint proyekmu
MODEL_SPECS = {
    "A · DnCNN (baseline)": {
        "config": ROOT / "configs" / "a_dncnn.yaml",
        "ckpt": ROOT / "runs" / "a_dncnn" / "best.pt",
    },
    "B · NAFNet-lite (L1)": {
        "config": ROOT / "configs" / "b_nafnet.yaml",
        "ckpt": ROOT / "runs" / "b_nafnet" / "best.pt",
    },
    "C · NAFNet-lite + GAN": {
        "config": ROOT / "configs" / "c_gan.yaml",
        "ckpt": ROOT / "runs" / "c_gan" / "step_6000.pt",
        "fallback_ckpt": ROOT / "runs" / "c_gan" / "best.pt",
    },
}

MODE_CROP = "Potong bagian tengah (crop)"
MODE_RESIZE = "Perkecil (resize)"
MODE_FULL = "Ukuran penuh (bisa lambat)"


# ----------------------------------------------------------------------------- utilitas gambar & tampilan
def show(img, caption=None):
    try:
        st.image(img, caption=caption, width="stretch")
    except Exception:
        st.image(img, caption=caption, use_container_width=True)


def show_table(df):
    try:
        st.dataframe(df, hide_index=True, width="stretch")
    except Exception:
        st.dataframe(df, hide_index=True, use_container_width=True)


def prepare_image(file_bytes: bytes, mode: str, max_side: int):
    img = Image.open(io.BytesIO(file_bytes))
    arr = to_rgb_uint8(img)
    h, w = arr.shape[:2]
    note = None

    if mode == MODE_FULL or max(h, w) <= max_side:
        return arr, note

    if mode == MODE_CROP:
        nh, nw = min(h, max_side), min(w, max_side)
        y0, x0 = (h - nh) // 2, (w - nw) // 2
        arr = arr[y0 : y0 + nh, x0 : x0 + nw]
        note = f"Foto asli ({w}×{h} px) dipotong bagian tengahnya menjadi {nw}×{nh} px agar karakter derau tetap asli."
    elif mode == MODE_RESIZE:
        scale = max_side / max(h, w)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        arr = np.array(Image.fromarray(arr).resize((nw, nh), Image.BICUBIC))
        note = f"Foto asli ({w}×{h} px) diperkecil menjadi {nw}×{nh} px."

    return arr, note


def adjust_brightness(arr: np.ndarray, factor: float) -> np.ndarray:
    if factor == 1.0:
        return arr
    return np.clip(arr.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def to_display(arr: np.ndarray, brightness: float, max_w: int = 800) -> Image.Image:
    im = Image.fromarray(adjust_brightness(arr, brightness))
    if im.width > max_w:
        nh = max(1, int(round(im.height * (max_w / im.width))))
        im = im.resize((max_w, nh), Image.BILINEAR)
    return im


def crop_window(arr: np.ndarray, fx: float, fy: float, size: int):
    h, w = arr.shape[:2]
    s = min(size, h, w)
    x0 = int(round(fx * (w - s)))
    y0 = int(round(fy * (h - s)))
    x0 = max(0, min(x0, w - s))
    y0 = max(0, min(y0, h - s))
    return arr[y0 : y0 + s, x0 : x0 + s], (x0, y0, x0 + s, y0 + s)


def locator_image(arr: np.ndarray, box, brightness: float, max_w: int = 500) -> Image.Image:
    im = Image.fromarray(adjust_brightness(arr, brightness)).copy()
    draw = ImageDraw.Draw(im)
    lw = max(2, min(im.size) // 150)
    draw.rectangle(box, outline=(255, 60, 60), width=lw)
    if im.width > max_w:
        nh = max(1, int(round(im.height * (max_w / im.width))))
        im = im.resize((max_w, nh), Image.BILINEAR)
    return im


def zoom_view(crop_arr: np.ndarray, brightness: float, target_w: int = 420) -> Image.Image:
    im = Image.fromarray(adjust_brightness(crop_arr, brightness))
    return im.resize((target_w, target_w), Image.NEAREST)


def to_png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@st.cache_resource(show_spinner=False)
def get_lpips_model():
    return lpips.LPIPS(net="alex").eval()


def compute_metrics(pred: np.ndarray, ref: np.ndarray, patch_size: int = 256):
    p = pred.astype(np.float32) / 255.0
    r = ref.astype(np.float32) / 255.0
    mse = float(np.mean((p - r) ** 2))
    psnr_val = 99.0 if mse < 1e-12 else float(10.0 * np.log10(1.0 / mse))

    tp = torch.from_numpy(p).permute(2, 0, 1).unsqueeze(0)
    tr = torch.from_numpy(r).permute(2, 0, 1).unsqueeze(0)
    ssim_val = float(tm_ssim(tp, tr, data_range=1.0).item())

    # Hitung LPIPS per patch 256x256 lalu rata-rata agar konsisten dengan protokol evaluasi
    lpips_fn = get_lpips_model()
    tp_norm = tp * 2.0 - 1.0
    tr_norm = tr * 2.0 - 1.0
    _, _, h, w = tp_norm.shape

    with torch.inference_mode():
        if h >= patch_size and w >= patch_size:
            scores = []
            for y in range(0, h - patch_size + 1, patch_size):
                for x in range(0, w - patch_size + 1, patch_size):
                    val = lpips_fn(
                        tp_norm[:, :, y : y + patch_size, x : x + patch_size],
                        tr_norm[:, :, y : y + patch_size, x : x + patch_size],
                    ).item()
                    scores.append(float(val))
            lpips_val = float(np.mean(scores))
        else:
            lpips_val = float(lpips_fn(tp_norm, tr_norm).item())

    return psnr_val, ssim_val, lpips_val


# ----------------------------------------------------------------------------- model & inferensi (di-cache)
def parse_model_cfg(cfg_path: Path):
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if "model_name" in cfg:
        return cfg["model_name"], cfg.get("model_kwargs", {})
    m = cfg.get("model")
    if isinstance(m, str):
        return m, cfg.get("model_kwargs", {})
    if isinstance(m, dict):
        for key in ("name", "type", "arch", "model_name"):
            if key in m:
                kwargs = m.get("kwargs", m.get("model_kwargs", {k: v for k, v in m.items() if k != key}))
                return m[key], kwargs
    raise ValueError(f"Format config model tidak dikenali di {cfg_path}. Keys: {list(cfg.keys())}")


@st.cache_resource(show_spinner=False)
def get_model(ckpt_path: str, cfg_path: str):
    name, kwargs = parse_model_cfg(Path(cfg_path))
    model = load_for_inference(ckpt_path, name, kwargs)
    with torch.inference_mode():
        model(torch.zeros(1, 3, 32, 32))  # pemanasan CPU
    return model, count_params(model)


@st.cache_data(show_spinner=False, max_entries=8)
def load_image(file_bytes: bytes, mode: str, max_side: int):
    return prepare_image(file_bytes, mode, max_side)


@st.cache_data(show_spinner=False, max_entries=24)
def run_model(file_bytes: bytes, mode: str, max_side: int, ckpt_path: str, cfg_path: str, tile: int, threads: int):
    torch.set_num_threads(threads)
    arr, _ = prepare_image(file_bytes, mode, max_side)
    model, _ = get_model(ckpt_path, cfg_path)
    try:
        out, ms = denoise_tiled(model, arr, tile=tile)
    except TypeError:
        out, ms = denoise_tiled(model, arr)
    return out, ms / 1000.0


# ----------------------------------------------------------------------------- halaman utama
avail = {}
for label, spec in MODEL_SPECS.items():
    ckpt = spec["ckpt"]
    if not ckpt.is_file() and "fallback_ckpt" in spec and spec["fallback_ckpt"].is_file():
        ckpt = spec["fallback_ckpt"]
    if ckpt.is_file() and spec["config"].is_file():
        avail[label] = {"ckpt": str(ckpt), "config": str(spec["config"])}

st.title("Denoising foto low-light smartphone")
st.caption(
    "Tiga model ringan (A DnCNN, B NAFNet-lite, C NAFNet-lite + PatchGAN) dilatih pada SIDD sRGB. "
    "Seluruh inferensi berjalan di CPU."
)

if not avail:
    st.error(
        f"Tidak ada checkpoint ditemukan di `{ROOT / 'runs'}`.\n\n"
        "Pastikan file `runs/a_dncnn/best.pt`, `runs/b_nafnet/best.pt`, dan `runs/c_gan/step_6000.pt` sudah tersedia."
    )
    st.stop()

with st.sidebar:
    st.header("Pengaturan")
    chosen = st.multiselect("Model yang dibandingkan", list(avail), default=list(avail))
    mode = st.radio(
        "Jika foto besar",
        [MODE_CROP, MODE_RESIZE, MODE_FULL],
        help=(
            "Memotong bagian tengah mempertahankan karakter derau asli. Mengecilkan foto ikut menghaluskan "
            "derau sehingga hasilnya tampak lebih bersih dari yang sebenarnya. Ukuran penuh bisa lambat di CPU."
        ),
    )
    max_side = st.select_slider(
        "Sisi terpanjang maksimum (px)",
        options=[512, 768, 1024, 1536, 2048],
        value=512,
        disabled=(mode == MODE_FULL),
    )
    tile = st.select_slider(
        "Ukuran tile inferensi (px)",
        options=[128, 192, 256, 384, 512],
        value=512,
        help="Disarankan sama dengan sisi maksimum (512 px) agar NAFNet tidak kehilangan konteks global di pinggir tile.",
    )
    n_cpu = os.cpu_count() or 1
    threads = st.slider("Thread CPU", 1, n_cpu, min(4, n_cpu)) if n_cpu > 1 else 1
    st.divider()
    brightness = st.slider(
        "Kecerahan tampilan",
        1.0,
        3.0,
        1.5,
        0.1,
        help="Hanya memengaruhi tampilan di layar. Metrik dan file unduhan memakai gambar asli.",
    )

c_up, c_ref = st.columns(2)
up = c_up.file_uploader("Foto noisy (PNG/JPG)", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"])
ref_up = c_ref.file_uploader(
    "Foto referensi bersih / ground truth (opsional)",
    type=["png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"],
    help="Jika diisi, PSNR, SSIM, dan LPIPS (patch-wise 256x256) dihitung. Ukuran harus sama dengan foto noisy.",
)

if up is None:
    st.info("Unggah foto untuk memulai. Contoh uji: file *NOISY_SRGB* dari SIDD (dan *GT_SRGB* sebagai referensi).")
    if RESULTS_CSV.is_file():
        with st.expander("Lihat Ringkasan Evaluasi Resmi (results.csv)"):
            show_table(pd.read_csv(RESULTS_CSV))
    st.stop()

if not chosen:
    st.warning("Pilih minimal satu model di sidebar.")
    st.stop()

file_bytes = up.getvalue()
inp, note = load_image(file_bytes, mode, max_side)
ref = None
if ref_up is not None:
    ref_arr, _ = load_image(ref_up.getvalue(), mode, max_side)
    if ref_arr.shape == inp.shape:
        ref = ref_arr
    else:
        st.warning("Ukuran foto referensi berbeda dengan foto noisy, sehingga PSNR/SSIM/LPIPS tidak dihitung.")
if note:
    st.info(note)

results = {}
with st.spinner("Memproses di CPU…"):
    for name in chosen:
        info = avail[name]
        out, sec = run_model(file_bytes, mode, max_side, info["ckpt"], info["config"], tile, threads)
        _, n_params = get_model(info["ckpt"], info["config"])
        results[name] = dict(out=out, sec=sec, params=n_params)

panels = [("Input (noisy)", inp)] + [(n, r["out"]) for n, r in results.items()]
if ref is not None:
    panels.append(("Ground truth", ref))

tab_cmp, tab_zoom, tab_metric, tab_eval = st.tabs(
    ["Perbandingan", "Zoom detail", "Metrik dan unduhan", "Ringkasan Evaluasi"]
)

with tab_cmp:
    st.caption(
        "Foto diperkecil agar muat di layar, sehingga derau halus kurang terlihat. "
        "Gunakan tab Zoom detail untuk melihat piksel aslinya."
    )
    for col, (title, arr) in zip(st.columns(len(panels)), panels):
        with col:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                show(to_display(arr, brightness, 800), caption=f"{arr.shape[1]}×{arr.shape[0]} px")

with tab_zoom:
    z1, z2, z3 = st.columns(3)
    size = z1.slider("Ukuran area (px)", 32, 256, 128, 16)
    fx = z2.slider("Posisi horizontal (%)", 0, 100, 50) / 100
    fy = z3.slider("Posisi vertikal (%)", 0, 100, 50) / 100
    _, box = crop_window(inp, fx, fy, size)
    left, right = st.columns([1, 3])
    with left:
        st.markdown("**Lokasi area**")
        show(locator_image(inp, box, brightness, 500))
    with right:
        for col, (title, arr) in zip(st.columns(len(panels)), panels):
            with col:
                st.markdown(f"**{title}**")
                show(zoom_view(crop_window(arr, fx, fy, size)[0], brightness, 420))

with tab_metric:
    rows = []
    if ref is not None:
        p, s, lp = compute_metrics(inp, ref)
        rows.append(
            {
                "Model": "Input (tanpa denoising)",
                "PSNR (dB)": round(p, 2),
                "SSIM": round(s, 4),
                "LPIPS (↓)": round(lp, 4),
                "Waktu CPU (detik)": None,
                "Parameter (juta)": None,
            }
        )
    for name, r in results.items():
        row = {"Model": name}
        if ref is not None:
            p, s, lp = compute_metrics(r["out"], ref)
            row.update({"PSNR (dB)": round(p, 2), "SSIM": round(s, 4), "LPIPS (↓)": round(lp, 4)})
        row.update({"Waktu CPU (detik)": round(r["sec"], 2), "Parameter (juta)": round(r["params"] / 1e6, 2)})
        rows.append(row)

    show_table(pd.DataFrame(rows))
    if ref is None:
        st.caption(
            "Tanpa foto referensi, hanya waktu dan ukuran model yang ditampilkan. "
            "Penilaian kualitas dilakukan secara visual."
        )
    else:
        st.caption(
            "Catatan: Metrik di atas dihitung hanya pada 1 sampel foto ini (LPIPS dirata-rata per patch 256×256). "
            "Untuk performa resmi pada ribuan patch uji, lihat tab Ringkasan Evaluasi."
        )

    st.markdown("**Unduh hasil (gambar asli, tidak dicerahkan)**")
    for i, (col, (name, r)) in enumerate(zip(st.columns(len(results)), results.items())):
        short = name.split(" ")[0]
        col.download_button(
            f"Unduh {short}",
            to_png_bytes(r["out"]),
            file_name=f"hasil_{short}.png",
            mime="image/png",
            key=f"dl_{i}",
        )

with tab_eval:
    st.subheader("Hasil Evaluasi Resmi (Test Set SIDD-Small)")
    st.caption(
        "Rata-rata metrik pada seluruh held-out test set (`test`: 6.487 patch, `test_lowlight`: 3.407 patch) "
        "yang diukur menggunakan protokol seragam (`scripts/eval.py`)."
    )
    if RESULTS_CSV.is_file():
        df_eval = pd.read_csv(RESULTS_CSV)
        show_table(df_eval)
    else:
        st.info(f"File `{RESULTS_CSV}` belum ditemukan. Letakkan `results.csv` di folder `results/` agar tampil di sini.")

st.caption(
    "Catatan: model C (GAN) dapat memunculkan tekstur halus yang tidak ada pada foto asli. "
    "Bandingkan dengan input dan ground truth di tab Zoom detail."
)

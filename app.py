"""
MNIST Denoising Autoencoder — interactive demo (Streamlit)

Run locally :  streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

import model as M
import utils as U

ROOT = Path(__file__).resolve().parent
ss = st.session_state

st.set_page_config(
    page_title="MNIST Denoiser · Autoencoder Demo",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================================== #
# Styling
# =========================================================================== #
st.markdown(
    """
<style>
:root{
  --bg:#0B1020; --card:#131A2E; --card2:#182140; --line:#232C4A;
  --text:#E6E9F2; --muted:#8A93AD; --accent:#7C5CFF; --cyan:#22D3EE; --pink:#F472B6;
  --green:#34D399; --amber:#FBBF24;
}
#MainMenu, footer {visibility:hidden;}
header[data-testid="stHeader"]{background:transparent;}
.block-container{padding-top:1.6rem; padding-bottom:3rem; max-width:1280px;}
h1,h2,h3,h4{letter-spacing:-0.01em;}

/* ---------- hero ---------- */
.hero{
  position:relative; overflow:hidden; padding:30px 34px; border-radius:20px; margin-bottom:18px;
  background: radial-gradient(1200px 300px at 0% 0%, rgba(124,92,255,.35), transparent 60%),
              radial-gradient(900px 300px at 100% 100%, rgba(34,211,238,.22), transparent 60%),
              linear-gradient(135deg,#131A2E,#0F1530);
  border:1px solid var(--line);
}
.hero h1{margin:0; font-size:2.15rem; font-weight:800; color:#fff;}
.hero h1 span{background:linear-gradient(90deg,var(--accent),var(--cyan)); -webkit-background-clip:text; background-clip:text; color:transparent;}
.hero p{margin:.45rem 0 1rem 0; color:#B9C0D8; font-size:1.02rem; max-width:780px;}
.badge{display:inline-block; padding:5px 12px; margin:0 8px 6px 0; border-radius:999px; font-size:.78rem; font-weight:600;
  background:rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.12); color:#D9DEF0;}
.badge b{color:var(--cyan);}

/* ---------- pipeline stepper ---------- */
.steps{display:flex; gap:10px; margin:6px 0 18px 0; flex-wrap:wrap;}
.step{flex:1; min-width:150px; display:flex; align-items:center; gap:10px; padding:10px 14px; border-radius:14px;
  background:var(--card); border:1px solid var(--line); font-weight:600; font-size:.9rem; color:var(--text);}
.step i{font-style:normal; width:26px; height:26px; border-radius:50%; display:grid; place-items:center; font-size:.8rem;
  background:linear-gradient(135deg,var(--accent),var(--cyan)); color:#fff;}
.step small{display:block; font-weight:400; color:var(--muted); font-size:.72rem; margin-top:1px;}

/* ---------- panels ---------- */
.block-title{display:flex; align-items:center; gap:10px; font-weight:700; font-size:1.05rem; margin:16px 0 8px 0;}
.pill{font-size:.72rem; font-weight:600; padding:3px 10px; border-radius:999px; background:rgba(124,92,255,.18);
  color:#C9BDFF; border:1px solid rgba(124,92,255,.4);}
.pill.warn{background:rgba(251,191,36,.12); color:var(--amber); border-color:rgba(251,191,36,.4);}
.pill.ok{background:rgba(52,211,153,.12); color:var(--green); border-color:rgba(52,211,153,.4);}
.ptitle{font-weight:700; font-size:.95rem; color:var(--text); margin-bottom:1px;}
.psub{color:var(--muted); font-size:.78rem; margin-bottom:6px; min-height:1.1rem;}
[data-testid="stImage"] img{border-radius:12px; border:1px solid var(--line); background:#000;}
.card{background:var(--card); border:1px solid var(--line); border-radius:16px; padding:18px 20px;}
.card h4{margin:0 0 6px 0;}
.card p, .card li{color:#B9C0D8; font-size:.93rem;}
.kpi{background:var(--card); border:1px solid var(--line); border-radius:16px; padding:16px 18px;}
.kpi .l{color:var(--muted); font-size:.78rem; text-transform:uppercase; letter-spacing:.06em;}
.kpi .v{font-size:1.7rem; font-weight:800; color:#fff; margin-top:2px;}
.kpi .d{font-size:.82rem; color:var(--green); font-weight:600;}

[data-testid="stMetric"]{background:var(--card); border:1px solid var(--line); border-radius:14px; padding:12px 16px;}
[data-testid="stMetricLabel"]{color:var(--muted);}
section[data-testid="stSidebar"]{background:#0E1428; border-right:1px solid var(--line);}
section[data-testid="stSidebar"] h3{font-size:.95rem; text-transform:uppercase; letter-spacing:.08em; color:#AAB3D1; margin-top:.4rem;}
.brand{display:flex; align-items:center; gap:10px; font-weight:800; font-size:1.15rem; margin-bottom:6px;}
.brand span{width:34px; height:34px; border-radius:10px; display:grid; place-items:center;
  background:linear-gradient(135deg,var(--accent),var(--cyan));}
button[kind="primary"]{background:linear-gradient(135deg,var(--accent),#5B8CFF)!important; border:0!important;}
.stTabs [data-baseweb="tab-list"]{gap:6px;}
.stTabs [data-baseweb="tab"]{background:var(--card); border:1px solid var(--line); border-radius:12px 12px 0 0; padding:9px 18px;}
.stTabs [aria-selected="true"]{background:var(--card2)!important; border-bottom-color:var(--accent)!important;}
.foot{color:var(--muted); font-size:.8rem; text-align:center; margin-top:28px;}
</style>
""",
    unsafe_allow_html=True,
)

# =========================================================================== #
# Cached resources
# =========================================================================== #
NB_RESULTS = {  # numbers reported in the notebook (Test set, sigma = 0.4, 30 epochs)
    "noisy": {"mse": 0.0797, "psnr": 11.00},
    "32": {"mse": 0.015348, "psnr": 18.68},
    "64": {"mse": 0.013572, "psnr": 19.16},
}
TRAINED_SIGMA = 0.4


@st.cache_resource(show_spinner="Loading model…")
def get_model(dim: int):
    return M.load_model(dim)


@st.cache_data(show_spinner="Loading MNIST test set…")
def get_mnist():
    try:
        return M.load_mnist_test()
    except Exception:  # offline / download blocked -> app still works with uploads
        return None


def param_count(latent: int) -> int:
    dims = [784, 256, 128, latent, 128, 256, 784]
    return sum(a * b + b for a, b in zip(dims[:-1], dims[1:]))


def load_perf() -> tuple[dict, str]:
    p = ROOT / "models" / "metrics.json"
    if p.exists():
        try:
            data = json.loads(p.read_text())["results"]
            first = next(iter(data.values()))
            out = {"noisy": {"mse": first["noisy_mse"], "psnr": first["noisy_psnr"]}}
            for k, v in data.items():
                out[k] = {"mse": v["recon_mse"], "psnr": v["recon_psnr"]}
            return out, "your latest training run (models/metrics.json)"
        except Exception:
            pass
    return NB_RESULTS, "the project notebook (Test set, 30 epochs)"


def load_history() -> tuple[dict, str]:
    for p, src in ((ROOT / "models" / "history.json", "latest training run"),
                   (ROOT / "assets" / "notebook_history.json", "project notebook")):
        if p.exists():
            try:
                return json.loads(p.read_text()), src
            except Exception:
                continue
    return {}, ""


# =========================================================================== #
# Plot helpers
# =========================================================================== #
def style(fig: go.Figure, title: str = "", height: int = 320) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height, title=dict(text=title, font=dict(size=14)),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=44 if title else 12, b=10),
        font=dict(color=U.TEXT), legend=dict(orientation="h", y=-0.2),
    )
    fig.update_xaxes(gridcolor="#1E2745", zeroline=False)
    fig.update_yaxes(gridcolor="#1E2745", zeroline=False)
    return fig


def hist_fig(clean, noisy, recons: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_histogram(x=clean.ravel(), name="Original", marker_color=U.GREEN, opacity=.75, nbinsx=25)
    fig.add_histogram(x=noisy.ravel(), name="Noisy", marker_color=U.AMBER, opacity=.65, nbinsx=25)
    cols = {32: U.CYAN, 64: U.PINK}
    for d, r in recons.items():
        fig.add_histogram(x=r.ravel(), name=f"Denoised · L{d}", marker_color=cols[d], opacity=.6, nbinsx=25)
    fig.update_layout(barmode="overlay")
    fig.update_yaxes(type="log", title="pixels (log)")
    fig.update_xaxes(title="pixel intensity")
    return style(fig, "Pixel intensity distribution")


def profile_fig(row: int, clean, noisy, recons: dict) -> go.Figure:
    x = np.arange(28)
    fig = go.Figure()
    fig.add_scatter(x=x, y=noisy[row], name="Noisy", mode="lines", line=dict(color=U.AMBER, width=1.5), opacity=.8)
    fig.add_scatter(x=x, y=clean[row], name="Original", mode="lines", line=dict(color=U.GREEN, width=3))
    cols = {32: U.CYAN, 64: U.PINK}
    for d, r in recons.items():
        fig.add_scatter(x=x, y=r[row], name=f"Denoised · L{d}", mode="lines+markers",
                        line=dict(color=cols[d], width=2.5, dash="dot"), marker=dict(size=5))
    fig.update_yaxes(range=[-0.05, 1.05], title="intensity")
    fig.update_xaxes(title="column (px)")
    return style(fig, f"Intensity profile along row {row}")


def latent_fig(z: np.ndarray, d: int) -> go.Figure:
    fig = go.Figure(go.Bar(x=np.arange(d), y=z, marker=dict(color=z, colorscale=[[0, "#2A2F57"], [1, U.ACCENT]])))
    fig.update_xaxes(title="latent unit")
    fig.update_yaxes(title="activation")
    active = int((z > 1e-6).sum())
    return style(fig, f"Bottleneck code · {active}/{d} units active", height=320)


def small_card(label: str, value: str, delta: str = "") -> str:
    return f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div><div class="d">{delta}</div></div>'


# =========================================================================== #
# Fallback: train in-app when no weights are present
# =========================================================================== #
def training_panel(missing: list[int]) -> None:
    st.markdown(
        f"""<div class="card"><h4>⚙️ Model weights not found</h4>
        <p>The app needs <code>model_{'.pt</code>, <code>model_'.join(map(str, missing))}.pt</code> in the
        <code>models/</code> folder. The best option is to copy the files exported by your notebook.
        If you don't have them, train the models right here (CPU is fine — it takes a few minutes).</p></div>""",
        unsafe_allow_html=True,
    )
    st.write("")
    c1, c2 = st.columns([1, 2])
    epochs = c1.select_slider("Epochs", options=[5, 10, 20, 30], value=10,
                              help="The notebook used 30 epochs (best accuracy).")
    c2.write("")
    c2.write("")
    if c2.button("🚀 Train models now", type="primary"):
        from train_model import run_training  # imported lazily: only needed here

        bar = st.progress(0.0, text="Downloading MNIST & preparing data…")
        dims = tuple(M.LATENT_DIMS)

        def on_progress(i, n, ep, total, tr, va):
            bar.progress(min((i + ep / total) / n, 1.0),
                         text=f"Latent {dims[i]} · epoch {ep}/{total} · train {tr:.5f} · val {va:.5f}")

        run_training(dims, epochs=epochs, out_dir=ROOT / "models", progress=on_progress)
        st.cache_resource.clear()
        st.success("Training finished — reloading…")
        st.rerun()


# =========================================================================== #
# Hero
# =========================================================================== #
st.markdown(
    """
<div class="hero">
  <h1>MNIST <span>Image Denoiser</span></h1>
  <p>Pick a digit, corrupt it with noise, and watch a fully-connected <b>denoising autoencoder</b>
     (PyTorch) clean it up — then inspect exactly what the network changed.</p>
  <span class="badge">Autoencoder <b>784 → 256 → 128 → 32/64</b></span>
  <span class="badge">Trained on Gaussian noise <b>σ = 0.4</b></span>
  <span class="badge">Test PSNR <b>11.0 → 19.2 dB</b></span>
  <span class="badge">Loss <b>MSE</b> · Optimizer <b>Adam</b></span>
</div>
""",
    unsafe_allow_html=True,
)

avail = M.available_models()
if not avail:
    training_panel(list(M.LATENT_DIMS))
    st.stop()

mn = get_mnist()
mn_images, mn_labels = (mn if mn is not None else (None, None))

# =========================================================================== #
# Sidebar controls
# =========================================================================== #
ss.setdefault("seed", 42)
ss.setdefault("sample_pos", 0)


def _randomize_sample(n: int) -> None:
    ss["sample_pos"] = int(np.random.randint(n))


def _new_noise() -> None:
    ss["seed"] = int(np.random.randint(0, 1_000_000))


with st.sidebar:
    st.markdown('<div class="brand"><span>🧠</span> Denoiser Lab</div>', unsafe_allow_html=True)
    st.caption("Denoising autoencoder · MNIST")

    # ---- 1 · input -------------------------------------------------------- #
    st.markdown("### 1 · Input image")
    sources = ["MNIST test set", "Upload image"] if mn is not None else ["Upload image"]
    source = st.radio("Source", sources, horizontal=True, label_visibility="collapsed")

    clean, img_label, upload_ok = None, "", True
    if source == "MNIST test set":
        digit = st.selectbox("Digit", ["Any"] + list(range(10)))
        idxs = np.arange(len(mn_labels)) if digit == "Any" else np.where(mn_labels == digit)[0]
        ss["sample_pos"] = int(min(ss["sample_pos"], len(idxs) - 1))
        c1, c2 = st.columns([3, 2])
        pos = c1.number_input("Sample #", min_value=0, max_value=len(idxs) - 1, step=1, key="sample_pos")
        c2.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
        c2.button("🎲 Random", on_click=_randomize_sample, args=(len(idxs),), width="stretch")
        gidx = int(idxs[int(pos)])
        clean = (mn_images[gidx].astype(np.float32) / 255.0)
        img_label = f"MNIST test #{gidx} · label {int(mn_labels[gidx])}"
    else:
        up = st.file_uploader("Upload a digit picture", type=["png", "jpg", "jpeg", "bmp", "webp"],
                              help="Any picture of a handwritten digit. It is converted to a 28×28 grayscale image.")
        pol = st.selectbox("Background", ["Auto-detect", "Dark digit on light paper (invert)", "Keep as is"])
        mnist_style = st.checkbox("MNIST-style crop & centering", value=True,
                                  help="Crops to the digit, fits it in 20×20 and centres it — how MNIST was built.")
        if up is None:
            upload_ok = False
        else:
            polarity = {"Auto-detect": "auto", "Keep as is": "keep"}.get(pol, "invert")
            clean = U.preprocess_upload(Image.open(up), polarity, mnist_style)
            img_label = f"Uploaded · {up.name}"

    # ---- 2 · noise -------------------------------------------------------- #
    st.markdown("### 2 · Noise")
    noise_label = st.selectbox("Noise type", list(U.NOISE_TYPES))
    kind = U.NOISE_TYPES[noise_label]
    level = st.slider("Noise level", 0.0, 1.0, TRAINED_SIGMA, 0.05,
                      help="Gaussian/Speckle/Uniform: standard deviation. Salt & pepper: corrupted fraction = level / 2.")
    c1, c2 = st.columns([3, 2])
    c1.number_input("Seed", min_value=0, max_value=999_999, step=1, key="seed")
    c2.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
    c2.button("🔀 New", on_click=_new_noise, width="stretch", help="Draw a different noise pattern")
    seed = int(ss["seed"])
    if kind != "gaussian" or abs(level - TRAINED_SIGMA) > 0.25:
        st.caption("⚠️ Outside the training distribution (Gaussian, σ = 0.4) — expect weaker results.")

    # ---- 3 · model -------------------------------------------------------- #
    st.markdown("### 3 · Model")
    choices = [f"Latent {d}" for d in avail] + (["Compare both"] if len(avail) == 2 else [])
    default = choices.index("Latent 64") if "Latent 64" in choices else 0
    choice = st.radio("Latent size", choices, index=default, horizontal=True, label_visibility="collapsed")
    selected = avail if choice == "Compare both" else [int(choice.split()[-1])]
    missing = [d for d in M.LATENT_DIMS if d not in avail]
    st.caption("Latent = size of the bottleneck code (784 pixels → N numbers). Bigger keeps more detail.")

if not upload_ok:
    st.markdown(
        """<div class="card"><h4>👈 Upload a digit picture to start</h4>
        <p>Use a photo or a drawing of a single digit (0–9). Dark ink on light paper works great —
        the app inverts and centres it automatically, just like MNIST digits.</p></div>""",
        unsafe_allow_html=True,
    )
    st.stop()

# =========================================================================== #
# Core computation
# =========================================================================== #
models = {d: get_model(d) for d in selected}
noisy = U.add_noise(clean, kind, level, seed)
noisy_m = U.image_metrics(clean, noisy)
recons, latents, metrics = {}, {}, {}
for d in selected:
    r, z = M.denoise(models[d], noisy[None])
    recons[d], latents[d] = r[0], z[0]
    metrics[d] = U.image_metrics(clean, recons[d])
primary = selected[-1]

# =========================================================================== #
# Tabs
# =========================================================================== #
tab_demo, tab_lab, tab_perf, tab_about = st.tabs(
    ["🔬 Live demo", "🧪 Robustness lab", "📊 Model performance", "ℹ️ About"]
)

# --------------------------------------------------------------------------- #
# TAB 1 — Live demo
# --------------------------------------------------------------------------- #
with tab_demo:
    if missing:
        with st.expander(f"⚠️ model_{', model_'.join(map(str, missing))}.pt not found — train it"):
            training_panel(missing)

    st.markdown(
        f"""<div class="steps">
        <div class="step"><i>1</i><div>Select image<small>{img_label}</small></div></div>
        <div class="step"><i>2</i><div>Add noise<small>{noise_label} · level {level:.2f}</small></div></div>
        <div class="step"><i>3</i><div>Autoencoder<small>{' + '.join(f'Latent {d}' for d in selected)}</small></div></div>
        <div class="step"><i>4</i><div>Compare<small>denoised vs noisy</small></div></div>
        </div>""",
        unsafe_allow_html=True,
    )

    diff_mode = st.radio(
        "Difference map shows…",
        ["Noisy → Denoised  (what the model changed)", "Original → Denoised  (remaining error)"],
        horizontal=True,
    )
    vs_noisy = diff_mode.startswith("Noisy")

    for d in selected:
        recon = recons[d]
        diff = np.abs(noisy - recon) if vs_noisy else np.abs(clean - recon)
        ratio = 784 / d
        st.markdown(
            f'<div class="block-title">Autoencoder · Latent {d} <span class="pill">{ratio:.1f}× compression</span>'
            f'<span class="pill ok">{param_count(d):,} params</span></div>',
            unsafe_allow_html=True,
        )
        panels = [
            ("① Original", "clean 28×28 input", U.to_pil(clean)),
            ("② Noisy", f"{noise_label.split(' (')[0]} · level {level:.2f}", U.to_pil(noisy)),
            ("③ Denoised", f"output of Latent-{d} model", U.to_pil(recon)),
            ("④ Difference", "|noisy − denoised|" if vs_noisy else "|original − denoised|",
             U.to_pil(diff, cmap="magma", vmax=0.6)),
        ]
        cols = st.columns(4)
        for col, (t, sub, im) in zip(cols, panels):
            with col:
                st.markdown(f'<div class="ptitle">{t}</div><div class="psub">{sub}</div>', unsafe_allow_html=True)
                st.image(im, width="stretch")

        m = metrics[d]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("PSNR", f"{m['psnr']:.2f} dB", f"{m['psnr'] - noisy_m['psnr']:+.2f} dB vs noisy")
        red = (1 - m["mse"] / max(noisy_m["mse"], 1e-12)) * 100
        k2.metric("MSE", f"{m['mse']:.4f}", f"{-red:.0f}% vs noisy", delta_color="inverse")
        k3.metric("SSIM", f"{m['ssim']:.3f}", f"{m['ssim'] - noisy_m['ssim']:+.3f} vs noisy")
        k4.metric("Mean abs. change", f"{float(np.mean(np.abs(noisy - recon))):.3f}",
                  help="Average pixel change the model applied to the noisy image.")

    st.caption(
        "Brighter pixels in the difference map = larger change. Noisy-input quality: "
        f"PSNR {noisy_m['psnr']:.2f} dB · MSE {noisy_m['mse']:.4f} · SSIM {noisy_m['ssim']:.3f}. "
        "Higher PSNR / SSIM and lower MSE are better."
    )

    st.markdown("#### 🔎 Look inside")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(hist_fig(clean, noisy, recons), key="hist")
    with c2:
        st.plotly_chart(latent_fig(latents[primary], primary), key="latent")
    row = st.slider("Row to inspect", 0, 27, 14, help="Plots one horizontal line of pixels through the image.")
    st.plotly_chart(profile_fig(row, clean, noisy, recons), key="profile")

    # ---- downloads -------------------------------------------------------- #
    st.markdown("#### ⬇️ Export")
    pm = metrics[primary]
    d_primary = np.abs(noisy - recons[primary]) if vs_noisy else np.abs(clean - recons[primary])
    report = U.make_report_png(
        [("Original", clean, None, 1.0), (f"Noisy ({noise_label.split(' (')[0]}, {level:.2f})", noisy, None, 1.0),
         (f"Denoised (Latent {primary})", recons[primary], None, 1.0),
         ("|noisy − denoised|" if vs_noisy else "|original − denoised|", d_primary, "magma", 0.6)],
        "MNIST Denoising Autoencoder",
        f"PSNR {noisy_m['psnr']:.2f} → {pm['psnr']:.2f} dB   |   MSE {noisy_m['mse']:.4f} → {pm['mse']:.4f}   |   "
        f"SSIM {noisy_m['ssim']:.3f} → {pm['ssim']:.3f}",
    )
    e1, e2, e3 = st.columns(3)
    e1.download_button("Download comparison (PNG)", report, "denoising_report.png", "image/png", width="stretch")
    e2.download_button("Download denoised image", U.pil_to_png_bytes(U.to_pil(recons[primary], 10)),
                       "denoised.png", "image/png", width="stretch")
    e3.download_button("Download noisy image", U.pil_to_png_bytes(U.to_pil(noisy, 10)),
                       "noisy.png", "image/png", width="stretch")

# --------------------------------------------------------------------------- #
# TAB 2 — Robustness lab
# --------------------------------------------------------------------------- #
with tab_lab:
    st.markdown("### Noise-level sweep")
    st.caption(f"Same image and seed, noise type = **{noise_label}**, level from 0.1 to 1.0. "
               f"The models were trained at σ = {TRAINED_SIGMA} (dotted line).")
    levels = np.round(np.arange(0.1, 1.01, 0.1), 2)
    sweep_noisy = np.stack([U.add_noise(clean, kind, float(l), seed) for l in levels])
    sweep_rec = {d: M.denoise(models[d], sweep_noisy)[0] for d in selected}

    rows = [list(sweep_noisy)] + [list(sweep_rec[d]) for d in selected]
    labels = ["Noisy"] + [f"Denoised L{d}" for d in selected]
    st.image(U.montage(rows, labels, [f"{l:.1f}" for l in levels], scale=3), width="stretch")

    mse_noisy = ((sweep_noisy - clean) ** 2).mean(axis=(1, 2))
    fig = go.Figure()
    fig.add_scatter(x=levels, y=[U.psnr_from_mse(m) for m in mse_noisy], name="Noisy input",
                    line=dict(color=U.MUTED, dash="dash"), mode="lines+markers")
    cols = {32: U.CYAN, 64: U.PINK}
    for d in selected:
        ms = ((sweep_rec[d] - clean) ** 2).mean(axis=(1, 2))
        fig.add_scatter(x=levels, y=[U.psnr_from_mse(m) for m in ms], name=f"Autoencoder · Latent {d}",
                        line=dict(color=cols[d], width=3), mode="lines+markers")
    if kind == "gaussian":
        fig.add_vline(x=TRAINED_SIGMA, line_dash="dot", line_color=U.AMBER,
                      annotation_text="trained σ", annotation_font_color=U.AMBER)
    fig.update_xaxes(title="noise level")
    fig.update_yaxes(title="PSNR (dB) — higher is better")
    st.plotly_chart(style(fig, "Image quality vs noise level", 360), key="sweep")

    # ---- noise types ----------------------------------------------------- #
    st.markdown("### Different noise types")
    st.caption(f"Latent {primary} model at level {level:.2f}. The network only saw **Gaussian** noise during training, "
               "so the other types show how well it generalises.")
    cols = st.columns(len(U.NOISE_TYPES))
    for col, (lab, k) in zip(cols, U.NOISE_TYPES.items()):
        nz = U.add_noise(clean, k, level, seed)
        rc = M.denoise(models[primary], nz[None])[0][0]
        pn, pr = U.image_metrics(clean, nz)["psnr"], U.image_metrics(clean, rc)["psnr"]
        with col:
            tag = '<span class="pill ok">trained on</span>' if k == "gaussian" else '<span class="pill warn">unseen</span>'
            st.markdown(f'<div class="ptitle">{lab.split(" (")[0]} {tag}</div>', unsafe_allow_html=True)
            st.image(U.montage([[nz, rc]], scale=4), width="stretch")
            st.caption(f"PSNR {pn:.1f} → **{pr:.1f} dB** ({pr - pn:+.1f})")

    # ---- gallery + benchmark (need the MNIST test set) --------------------- #
    if mn is not None:
        st.markdown("### One of each digit")
        st.caption("Ten test digits with your current noise settings, denoised by the selected model.")
        pick = []
        for dg in range(10):
            ids = np.where(mn_labels == dg)[0]
            pick.append(int(ids[seed % len(ids)]))
        g_clean = mn_images[pick].astype(np.float32) / 255.0
        g_noisy = U.add_noise(g_clean, kind, level, seed)
        g_rows = [list(g_clean), list(g_noisy)]
        g_labels = ["Original", "Noisy"]
        for d in selected:
            g_rows.append(list(M.denoise(models[d], g_noisy)[0]))
            g_labels.append(f"Denoised L{d}")
        st.image(U.montage(g_rows, g_labels, [str(i) for i in range(10)], scale=4), width="stretch")

        st.markdown("### Mini benchmark")
        b1, b2 = st.columns([2, 1])
        n_bench = b1.select_slider("Number of random test images", [200, 500, 1000, 2000], value=500)
        b2.write("")
        b2.write("")
        if b2.button("▶ Run benchmark", type="primary", width="stretch"):
            rng = np.random.default_rng(0)
            n_use = min(n_bench, len(mn_images))
            ids = rng.choice(len(mn_images), n_use, replace=False)
            cb = mn_images[ids].astype(np.float32) / 255.0
            nb = U.add_noise(cb, kind, level, seed)
            out = [("Noisy input", *U.batch_mse_psnr(cb, nb))]
            for d in selected:
                out.append((f"Autoencoder (Latent {d})", *U.batch_mse_psnr(cb, M.denoise(models[d], nb)[0])))
            ss["bench"] = dict(rows=out, n=n_use, kind=noise_label, level=level)
        if "bench" in ss:
            bench = ss["bench"]
            df = pd.DataFrame(bench["rows"], columns=["Model / Input", "Mean MSE ↓", "Mean PSNR (dB) ↑"])
            st.caption(f"{bench['n']} random test images · {bench['kind']} · level {bench['level']:.2f}")
            t1, t2 = st.columns([1, 1])
            t1.dataframe(df.style.format({"Mean MSE ↓": "{:.5f}", "Mean PSNR (dB) ↑": "{:.2f}"}),
                         hide_index=True)
            f = go.Figure(go.Bar(x=df["Model / Input"], y=df["Mean PSNR (dB) ↑"],
                                 marker_color=[U.MUTED, U.CYAN, U.PINK][: len(df)],
                                 text=[f"{v:.2f}" for v in df["Mean PSNR (dB) ↑"]], textposition="outside"))
            f.update_yaxes(title="PSNR (dB)")
            t2.plotly_chart(style(f, "", 260), key="bench_chart")
    else:
        st.info("MNIST test set could not be downloaded in this environment, so the gallery and benchmark are hidden.")

# --------------------------------------------------------------------------- #
# TAB 3 — Model performance
# --------------------------------------------------------------------------- #
with tab_perf:
    perf, perf_src = load_perf()
    st.caption(f"Numbers from {perf_src}. Noise: Gaussian σ = {TRAINED_SIGMA}.")
    noisy_mse, noisy_psnr = perf["noisy"]["mse"], perf["noisy"]["psnr"]
    pk = st.columns(len([k for k in perf if k != "noisy"]) + 1)
    pk[0].markdown(small_card("Noisy input", f"{noisy_psnr:.2f} dB", f"MSE {noisy_mse:.4f}"), unsafe_allow_html=True)
    for col, k in zip(pk[1:], [k for k in perf if k != "noisy"]):
        v = perf[k]
        col.markdown(
            small_card(f"Autoencoder · Latent {k}", f"{v['psnr']:.2f} dB",
                       f"+{v['psnr'] - noisy_psnr:.2f} dB · MSE −{(1 - v['mse'] / noisy_mse) * 100:.0f}%"),
            unsafe_allow_html=True,
        )
    st.write("")

    names = ["Noisy input"] + [f"Latent {k}" for k in perf if k != "noisy"]
    mses = [noisy_mse] + [perf[k]["mse"] for k in perf if k != "noisy"]
    psnrs = [noisy_psnr] + [perf[k]["psnr"] for k in perf if k != "noisy"]
    colors = [U.MUTED, U.CYAN, U.PINK][: len(names)]
    c1, c2 = st.columns(2)
    f1 = go.Figure(go.Bar(x=names, y=mses, marker_color=colors, text=[f"{v:.4f}" for v in mses], textposition="outside"))
    f1.update_yaxes(title="MSE")
    c1.plotly_chart(style(f1, "Test MSE (lower is better)"), key="perf_mse")
    f2 = go.Figure(go.Bar(x=names, y=psnrs, marker_color=colors, text=[f"{v:.2f}" for v in psnrs], textposition="outside"))
    f2.update_yaxes(title="dB")
    c2.plotly_chart(style(f2, "Test PSNR (higher is better)"), key="perf_psnr")

    hist, hist_src = load_history()
    if hist:
        st.markdown("#### Training curves")
        st.caption(f"From the {hist_src}.")
        hc = st.columns(len(hist))
        for col, (k, h) in zip(hc, hist.items()):
            ep = list(range(1, len(h["val_loss"]) + 1))
            f = go.Figure()
            f.add_scatter(x=ep, y=h["train_loss"], name="Train", line=dict(color=U.CYAN, width=3))
            f.add_scatter(x=ep, y=h["val_loss"], name="Validation", line=dict(color=U.PINK, width=3))
            best = int(np.argmin(h["val_loss"]))
            f.add_scatter(x=[best + 1], y=[h["val_loss"][best]], mode="markers", name="Best epoch",
                          marker=dict(size=11, color=U.AMBER, symbol="star"))
            f.update_xaxes(title="epoch")
            f.update_yaxes(title="MSE loss")
            col.plotly_chart(style(f, f"Latent {k}", 320), key=f"loss_{k}")

    st.markdown("#### Comparison table")
    rows = [{"Model": "Noisy input", "Test MSE": noisy_mse, "Test PSNR (dB)": noisy_psnr,
             "MSE reduction": "—", "Parameters": "—", "Compression": "—"}]
    for k in [k for k in perf if k != "noisy"]:
        rows.append({"Model": f"Autoencoder (Latent {k})", "Test MSE": perf[k]["mse"],
                     "Test PSNR (dB)": perf[k]["psnr"],
                     "MSE reduction": f"{(1 - perf[k]['mse'] / noisy_mse) * 100:.1f}%",
                     "Parameters": f"{param_count(int(k)):,}", "Compression": f"{784 / int(k):.1f}×"})
    st.dataframe(pd.DataFrame(rows).style.format({"Test MSE": "{:.5f}", "Test PSNR (dB)": "{:.2f}"}),
                 hide_index=True)

    st.markdown("#### Architecture")
    arch_dim = st.radio("Show architecture for", [f"Latent {d}" for d in M.LATENT_DIMS], horizontal=True)
    ld = int(arch_dim.split()[-1])
    dims = [784, 256, 128, ld, 128, 256, 784]
    names_l = ["Encoder · Linear + ReLU", "Encoder · Linear + ReLU", "Bottleneck · Linear + ReLU",
               "Decoder · Linear + ReLU", "Decoder · Linear + ReLU", "Output · Linear + Sigmoid"]
    arch = pd.DataFrame({
        "Layer": names_l,
        "Shape": [f"{a} → {b}" for a, b in zip(dims[:-1], dims[1:])],
        "Parameters": [f"{a * b + b:,}" for a, b in zip(dims[:-1], dims[1:])],
    })
    a1, a2 = st.columns([3, 2])
    a1.dataframe(arch, hide_index=True)
    a2.markdown(
        f"""<div class="card"><h4>Total: {param_count(ld):,} parameters</h4>
        <p>Each 28×28 image (784 pixels) is squeezed into <b>{ld} numbers</b> and rebuilt from them,
        so the network has to keep the digit's structure and drop the random noise.</p></div>""",
        unsafe_allow_html=True,
    )

    st.markdown("#### Training setup")
    st.dataframe(pd.DataFrame({
        "Hyper-parameter": ["Epochs", "Batch size", "Learning rate", "Optimizer", "Loss", "Noise", "Split", "Seed"],
        "Value": ["30", "128", "1e-3", "Adam", "MSE", f"Gaussian σ = {TRAINED_SIGMA}, clamped to [0, 1]",
                  "50,000 train / 10,000 val / 10,000 test", "42"],
    }), hide_index=True)

# --------------------------------------------------------------------------- #
# TAB 4 — About
# --------------------------------------------------------------------------- #
with tab_about:
    a, b = st.columns(2)
    with a:
        st.markdown(
            """<div class="card"><h4>How it works</h4>
            <ol>
            <li><b>Pick</b> an MNIST digit or upload your own picture.</li>
            <li><b>Corrupt</b> it with noise. During training the same noise is added to every image.</li>
            <li>The <b>encoder</b> compresses the noisy image into a small code (the bottleneck).</li>
            <li>The <b>decoder</b> rebuilds a clean image from that code only.</li>
            <li>The <b>difference map</b> shows which pixels the network changed.</li>
            </ol></div>""",
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown(
            """<div class="card"><h4>Metrics</h4>
            <ul>
            <li><b>MSE</b> — mean squared pixel error against the clean image (lower is better).</li>
            <li><b>PSNR</b> — 10·log₁₀(1/MSE), in dB (higher is better).</li>
            <li><b>SSIM</b> — structural similarity, 1.0 means identical structure.</li>
            </ul></div>""",
            unsafe_allow_html=True,
        )
    with b:
        st.markdown(
            """<div class="card"><h4>Good to know (limitations)</h4>
            <ul>
            <li>Trained only on <b>Gaussian noise σ = 0.4</b> — other noise types and much stronger noise are harder.</li>
            <li>A simple fully-connected autoencoder: outputs are slightly <b>blurry</b> and thin strokes can lose detail.</li>
            <li>Works on <b>28×28 grayscale digits</b>. Uploaded pictures are converted to that format first;
                messy photos may need the “Background” option adjusted.</li>
            <li>Results come from a single training run per latent size.</li>
            </ul></div>""",
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown(
            """<div class="card"><h4>Stack</h4>
            <p>PyTorch · Streamlit · NumPy · scikit-image · Plotly · Pillow</p>
            <p>Project: <i>AI Lab — MNIST Denoising Autoencoder</i></p></div>""",
            unsafe_allow_html=True,
        )

st.markdown('<div class="foot">MNIST Denoising Autoencoder · built with PyTorch & Streamlit</div>',
            unsafe_allow_html=True)

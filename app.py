import io
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import streamlit as st
from PIL import Image
from torchvision import datasets

st.set_page_config(page_title="MNIST Denoiser", page_icon="🧠", layout="wide")
st.markdown("""<style>
.hero{padding:26px 30px;border-radius:18px;margin-bottom:16px;border:1px solid #232C4A;
      background:linear-gradient(135deg,rgba(124,92,255,.35),rgba(34,211,238,.18)),#131A2E}
.hero h1{margin:0;color:#fff} .hero p{margin:.3rem 0 0;color:#B9C0D8}
[data-testid="stMetric"]{background:#131A2E;border:1px solid #232C4A;border-radius:14px;padding:10px 16px}
[data-testid="stImage"] img{border-radius:10px;border:1px solid #232C4A}
#MainMenu,footer{visibility:hidden}
</style>""", unsafe_allow_html=True)

st.markdown("""<div class="hero"><h1>🧠 MNIST Image Denoiser</h1>
<p>Pick a digit, add noise, and watch a denoising autoencoder clean it up.</p></div>""", unsafe_allow_html=True)

SIGMA = 0.4  # noise level the models were trained on


# ---------------- Model (same architecture as the notebook) ----------------
class AE(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                                     nn.Linear(128, d), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 256), nn.ReLU(),
                                     nn.Linear(256, 784), nn.Sigmoid())

    def forward(self, x):
        return self.decoder(self.encoder(x.view(-1, 784))).view(-1, 1, 28, 28)


@st.cache_resource
def load_model(d):
    m = AE(d)
    m.load_state_dict(torch.load(f"models/model_{d}.pt", map_location="cpu"))
    return m.eval()


@st.cache_data
def load_mnist():
    ds = datasets.MNIST("data", train=False, download=True)
    return ds.data.numpy() / 255.0, ds.targets.numpy()


# ---------------- Helpers ----------------
def denoise(d, x):
    with torch.no_grad():
        return load_model(d)(torch.from_numpy(x)[None, None])[0, 0].numpy()


def add_noise(x, kind, level, seed):
    rng = np.random.default_rng(seed)
    if kind == "Gaussian":
        x = x + rng.normal(0, level, x.shape)
    elif kind == "Speckle":
        x = x + x * rng.normal(0, level, x.shape)
    else:  # Salt & pepper: fraction of corrupted pixels = level / 2
        r, x = rng.random(x.shape), x.copy()
        x[r < level / 4], x[r > 1 - level / 4] = 0, 1
    return np.clip(x, 0, 1).astype(np.float32)


def mse(a, b):
    return float(np.mean((a - b) ** 2))


def psnr(a, b):
    return 10 * np.log10(1 / (mse(a, b) + 1e-10))


def show(col, title, img, heat=False):
    if heat:  # difference map: black -> orange -> yellow
        d = np.clip(img / 0.6, 0, 1)
        img = np.stack([d, d ** 2, d ** 4], axis=-1)
    img = np.repeat(np.repeat(img, 10, axis=0), 10, axis=1)  # enlarge, keep the pixel look
    col.markdown(f"**{title}**")
    col.image(img, clamp=True, width="stretch")


# ---------------- Sidebar ----------------
avail = [d for d in (32, 64) if os.path.exists(f"models/model_{d}.pt")]
if not avail:
    st.error("Put model_32.pt and model_64.pt (exported from the notebook) inside the `models/` folder.")
    st.stop()

with st.sidebar:
    st.header("1 · Image")
    source = st.radio("Source", ["MNIST test set", "Upload image"], horizontal=True)
    if source == "MNIST test set":
        images, labels = load_mnist()
        digit = st.selectbox("Digit", ["Any"] + list(range(10)))
        ids = np.arange(len(images)) if digit == "Any" else np.where(labels == digit)[0]
        i = st.number_input("Sample #", 0, len(ids) - 1, 0)
        clean = images[ids[i]].astype(np.float32)
    else:
        file = st.file_uploader("Upload a digit picture", type=["png", "jpg", "jpeg"])
        if file is None:
            st.info("Upload an image to start.")
            st.stop()
        img = np.asarray(Image.open(file).convert("L").resize((28, 28)), dtype=np.float32) / 255
        clean = 1 - img if img.mean() > 0.5 else img  # white digit on black background

    st.header("2 · Noise")
    kind = st.selectbox("Type", ["Gaussian", "Salt & pepper", "Speckle"])
    level = st.slider("Level", 0.0, 1.0, SIGMA, 0.05)
    seed = st.number_input("Seed", 0, 9999, 42)
    if kind != "Gaussian" or abs(level - SIGMA) > 0.25:
        st.caption("⚠️ Models were trained on Gaussian noise (0.4), so results may be weaker.")

    st.header("3 · Model")
    choice = st.radio("Latent size", [f"Latent {d}" for d in avail] + (["Compare both"] if len(avail) == 2 else []))
    selected = avail if choice == "Compare both" else [int(choice.split()[-1])]

# ---------------- Pipeline ----------------
noisy = add_noise(clean, kind, level, seed)
tab_demo, tab_perf = st.tabs(["🔬 Live demo", "📊 Model performance"])

with tab_demo:
    diff_mode = st.radio("Difference map shows", ["Noisy vs Denoised", "Original vs Denoised"], horizontal=True)

    for d in selected:
        out = denoise(d, noisy)
        diff = np.abs((noisy if diff_mode.startswith("Noisy") else clean) - out)
        st.subheader(f"Autoencoder · Latent {d}")
        c = st.columns(4)
        show(c[0], "1. Original", clean)
        show(c[1], f"2. Noisy ({kind}, {level:.2f})", noisy)
        show(c[2], "3. Denoised", out)
        show(c[3], f"4. Difference ({diff_mode})", diff, heat=True)

        m = st.columns(3)
        m[0].metric("PSNR", f"{psnr(clean, out):.2f} dB", f"{psnr(clean, out) - psnr(clean, noisy):+.2f} dB vs noisy")
        m[1].metric("MSE", f"{mse(clean, out):.4f}", f"{mse(clean, out) - mse(clean, noisy):+.4f} vs noisy",
                    delta_color="inverse")
        m[2].metric("Mean pixel change", f"{np.mean(np.abs(noisy - out)):.3f}")

    st.caption(f"Noisy input quality: PSNR {psnr(clean, noisy):.2f} dB · MSE {mse(clean, noisy):.4f}. "
               "Brighter pixels in the difference map = bigger change.")

    st.subheader("Quality vs noise level")
    levels = [round(0.1 * k, 1) for k in range(1, 11)]
    chart = pd.DataFrame({"Noisy input": [psnr(clean, add_noise(clean, kind, l, seed)) for l in levels]}, index=levels)
    for d in selected:
        chart[f"Latent {d}"] = [psnr(clean, denoise(d, add_noise(clean, kind, l, seed))) for l in levels]
    st.line_chart(chart, x_label="noise level", y_label="PSNR (dB)")

    buf = io.BytesIO()
    Image.fromarray((denoise(selected[-1], noisy) * 255).astype(np.uint8)).resize((280, 280), Image.NEAREST).save(buf, "PNG")
    st.download_button("⬇️ Download denoised image", buf.getvalue(), "denoised.png", "image/png")

with tab_perf:
    st.caption("Test-set results from the notebook (Gaussian noise 0.4, 30 epochs).")
    st.dataframe(pd.DataFrame({
        "Model": ["Noisy input", "Autoencoder (Latent 32)", "Autoencoder (Latent 64)"],
        "Test MSE": [0.0797, 0.01535, 0.01357],
        "Test PSNR (dB)": [11.00, 18.68, 19.16],
        "MSE reduction": ["-", "81%", "83%"],
    }), hide_index=True)
    st.markdown("**Architecture:** 784 → 256 → 128 → latent (32/64) → 128 → 256 → 784 · Loss: MSE · Optimizer: Adam")

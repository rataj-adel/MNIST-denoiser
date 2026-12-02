"""
utils.py
--------
Framework-free helpers (numpy / PIL / matplotlib only):
    - turning any uploaded picture into an MNIST-style 28x28 digit
    - noise generators
    - image-quality metrics (MSE / PSNR / MAE / SSIM)
    - rendering helpers (upscaling, heat-maps, montages, PNG report)
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from skimage.metrics import structural_similarity

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import colormaps  # noqa: E402

# --------------------------------------------------------------------------- #
# Palette (kept in sync with the CSS in app.py)
# --------------------------------------------------------------------------- #
BG = "#0B1020"
CARD = "#131A2E"
TEXT = "#E6E9F2"
MUTED = "#8A93AD"
ACCENT = "#7C5CFF"
CYAN = "#22D3EE"
PINK = "#F472B6"
GREEN = "#34D399"
AMBER = "#FBBF24"

NOISE_TYPES = {
    "Gaussian (training noise)": "gaussian",
    "Salt & pepper": "salt_pepper",
    "Speckle": "speckle",
    "Uniform": "uniform",
}


# --------------------------------------------------------------------------- #
# Pre-processing of arbitrary pictures  ->  MNIST-style 28x28 float image
# --------------------------------------------------------------------------- #
def preprocess_upload(img: Image.Image, polarity: str = "auto", mnist_style: bool = True) -> np.ndarray:
    """
    Convert any PIL image to a (28, 28) float32 array in [0, 1] with a WHITE
    digit on a BLACK background (the MNIST convention).

    polarity    : "auto" | "invert" | "keep"
    mnist_style : crop to the digit, fit into 20x20 and centre by centre-of-mass
                  (exactly how the original MNIST digits were prepared)
    """
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    arr = np.asarray(img.convert("L"), dtype=np.float32) / 255.0

    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if polarity == "invert" or (polarity == "auto" and border.mean() > 0.5):
        arr = 1.0 - arr

    # remove the background level, stretch to [0, 1]
    arr = np.clip(arr - np.median(np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])), 0, None)
    if arr.max() > 1e-6:
        arr = arr / arr.max()

    mask = arr > 0.2
    if mnist_style and mask.any():
        ys, xs = np.where(mask)
        crop = arr[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
        h, w = crop.shape
        scale = 20.0 / max(h, w)
        nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
        small = Image.fromarray((crop * 255).astype(np.uint8)).resize((nw, nh), Image.LANCZOS)
        canvas = np.zeros((28, 28), dtype=np.float32)
        top, left = (28 - nh) // 2, (28 - nw) // 2
        canvas[top: top + nh, left: left + nw] = np.asarray(small, dtype=np.float32) / 255.0
        # centre of mass -> (14, 14)
        tot = canvas.sum()
        if tot > 0:
            cy = (canvas.sum(axis=1) * np.arange(28)).sum() / tot
            cx = (canvas.sum(axis=0) * np.arange(28)).sum() / tot
            dy = int(np.clip(round(13.5 - cy), -4, 4))
            dx = int(np.clip(round(13.5 - cx), -4, 4))
            canvas = np.roll(np.roll(canvas, dy, axis=0), dx, axis=1)
        return np.clip(canvas, 0, 1).astype(np.float32)

    # simple fallback: pad to a square, resize to 28x28
    h, w = arr.shape
    side = max(h, w)
    sq = np.zeros((side, side), dtype=np.float32)
    sq[(side - h) // 2: (side - h) // 2 + h, (side - w) // 2: (side - w) // 2 + w] = arr
    out = Image.fromarray((sq * 255).astype(np.uint8)).resize((28, 28), Image.LANCZOS)
    return (np.asarray(out, dtype=np.float32) / 255.0).clip(0, 1)


# --------------------------------------------------------------------------- #
# Noise
# --------------------------------------------------------------------------- #
def add_noise(img: np.ndarray, kind: str, level: float, seed: int) -> np.ndarray:
    """
    Works on a single image or a batch. `level` is the noise strength:
      gaussian    : std-dev of N(0, level^2)  (what the model was trained on, 0.4)
      speckle     : multiplicative Gaussian, x + x * N(0, level^2)
      uniform     : uniform noise with the same std-dev as `level`
      salt_pepper : fraction of corrupted pixels = level / 2 (half salt, half pepper)
    """
    rng = np.random.default_rng(int(seed))
    x = img.astype(np.float32).copy()
    if kind == "gaussian":
        x = x + rng.normal(0.0, level, x.shape)
    elif kind == "speckle":
        x = x + x * rng.normal(0.0, level, x.shape)
    elif kind == "uniform":
        x = x + rng.uniform(-1.0, 1.0, x.shape) * level * np.sqrt(3.0)
    elif kind == "salt_pepper":
        density = float(np.clip(level, 0, 1)) * 0.5
        r = rng.random(x.shape)
        x[r < density / 2] = 0.0
        x[(r >= density / 2) & (r < density)] = 1.0
    else:
        raise ValueError(f"unknown noise type: {kind}")
    return np.clip(x, 0.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def psnr_from_mse(mse: float) -> float:
    return float(10.0 * np.log10(1.0 / (mse + 1e-10)))


def image_metrics(ref: np.ndarray, test: np.ndarray) -> dict:
    """Quality of `test` w.r.t. the clean reference `ref` (both (28, 28) in [0, 1])."""
    mse = float(np.mean((ref - test) ** 2))
    return {
        "mse": mse,
        "psnr": psnr_from_mse(mse),
        "mae": float(np.mean(np.abs(ref - test))),
        "ssim": float(structural_similarity(ref, test, data_range=1.0, win_size=7)),
    }


def batch_mse_psnr(ref: np.ndarray, test: np.ndarray) -> tuple[float, float]:
    """Mean per-image MSE and PSNR over a batch (same definition as the notebook)."""
    mse = ((ref - test) ** 2).mean(axis=(1, 2))
    psnr = 10.0 * np.log10(1.0 / (mse + 1e-10))
    return float(mse.mean()), float(psnr.mean())


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def to_pil(img: np.ndarray, scale: int = 10, cmap: str | None = None, vmin: float = 0.0, vmax: float = 1.0) -> Image.Image:
    """Upscale with nearest-neighbour (keeps the pixel look). `cmap` -> heat-map."""
    v = np.clip((img - vmin) / max(vmax - vmin, 1e-8), 0, 1)
    if cmap:
        rgb = (colormaps[cmap](v)[..., :3] * 255).astype(np.uint8)
    else:
        rgb = np.repeat((v * 255).astype(np.uint8)[..., None], 3, axis=2)
    h, w = img.shape[:2]
    return Image.fromarray(rgb).resize((w * scale, h * scale), Image.NEAREST)


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except Exception:  # very old Pillow
        return ImageFont.load_default()


def montage(
    rows: list[list[np.ndarray]],
    row_labels: list[str] | None = None,
    col_labels: list[str] | None = None,
    scale: int = 4,
    gap: int = 4,
) -> Image.Image:
    """Grid of 28x28 images with optional row / column labels (dark theme)."""
    n_rows, n_cols = len(rows), len(rows[0])
    cell = 28 * scale
    left = 110 if row_labels else 0
    top = 26 if col_labels else 0
    W = left + n_cols * cell + (n_cols + 1) * gap
    H = top + n_rows * cell + (n_rows + 1) * gap
    canvas = Image.new("RGB", (W, H), CARD)
    draw = ImageDraw.Draw(canvas)
    f = _font(13)
    for r, row in enumerate(rows):
        y = top + gap + r * (cell + gap)
        if row_labels:
            draw.text((8, y + cell // 2 - 8), row_labels[r], fill=TEXT, font=f)
        for c, im in enumerate(row):
            x = left + gap + c * (cell + gap)
            canvas.paste(to_pil(im, scale), (x, y))
    if col_labels:
        for c, lab in enumerate(col_labels):
            x = left + gap + c * (cell + gap)
            draw.text((x + 2, 6), lab, fill=MUTED, font=f)
    return canvas


def make_report_png(panels: list[tuple[str, np.ndarray, str | None, float]], title: str, footer: str) -> bytes:
    """Presentation-ready PNG: one row of panels (title, image, cmap, vmax)."""
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.1 * n, 4.2), facecolor=BG)
    axes = np.atleast_1d(axes)
    for ax, (name, im, cmap, vmax) in zip(axes, panels):
        ax.imshow(im, cmap=cmap or "gray", vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_title(name, color=TEXT, fontsize=11, pad=8)
        ax.axis("off")
    fig.suptitle(title, color=TEXT, fontsize=14, fontweight="bold", y=0.99)
    fig.text(0.5, 0.03, footer, color=MUTED, ha="center", fontsize=9.5)
    fig.subplots_adjust(top=0.84, bottom=0.12, left=0.02, right=0.98, wspace=0.08)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, facecolor=BG)
    plt.close(fig)
    return buf.getvalue()


def pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

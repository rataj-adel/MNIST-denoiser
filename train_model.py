"""
train_model.py
--------------
The notebook (AI_LAP_sec_MNIST_project.ipynb) converted to a plain Python script.

It reproduces the notebook pipeline end to end:
    1. Load MNIST
    2. Split 50k train / 10k val (+ 10k test), inject Gaussian noise (sigma = 0.4)
    3. Train the Basic Autoencoder for latent dims 32 and 64 (Adam, MSE, 30 epochs)
    4. Evaluate on the test set (MSE + PSNR)
    5. Save weights + metrics + loss history for the Streamlit app

Usage
-----
    python train_model.py                       # same settings as the notebook
    python train_model.py --epochs 10           # quicker run
    python train_model.py --latent 32 64 --noise 0.4 --out models

Outputs (in --out, default ./models):
    model_32.pt, model_64.pt, metrics.json, history.json
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split

from model import DATA_DIR, BasicAutoencoder

SEED = 42
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
NOISE_FACTOR = 0.4
EPOCHS = 30
TRAIN_SIZE, VAL_SIZE = 50_000, 10_000


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
# Data (notebook sections 2 & 3)
# --------------------------------------------------------------------------- #
class DenoisingMNISTDataset(Dataset):
    """Pairs (noisy image, clean image). Noise is generated once, reproducibly."""

    def __init__(self, images_u8: torch.Tensor, noise_factor: float, seed: int):
        clean = images_u8.float().div(255.0).unsqueeze(1)             # (N, 1, 28, 28)
        gen = torch.Generator().manual_seed(seed)
        noise = torch.randn(clean.shape, generator=gen) * noise_factor
        self.clean = clean
        self.noisy = torch.clamp(clean + noise, 0.0, 1.0)

    def __len__(self) -> int:
        return len(self.clean)

    def __getitem__(self, idx):
        return self.noisy[idx], self.clean[idx]


def build_loaders(noise_factor: float = NOISE_FACTOR, batch_size: int = BATCH_SIZE):
    from torchvision import datasets

    full_train = datasets.MNIST(root=str(DATA_DIR), train=True, download=True)
    test = datasets.MNIST(root=str(DATA_DIR), train=False, download=True)

    # Same split logic as the notebook: random_split with a seeded generator
    train_idx, val_idx = random_split(
        range(len(full_train)), [TRAIN_SIZE, VAL_SIZE],
        generator=torch.Generator().manual_seed(SEED),
    )
    train_ds = DenoisingMNISTDataset(full_train.data[train_idx.indices], noise_factor, SEED)
    val_ds = DenoisingMNISTDataset(full_train.data[val_idx.indices], noise_factor, SEED + 1)
    test_ds = DenoisingMNISTDataset(test.data, noise_factor, SEED + 2)

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False),
    )


# --------------------------------------------------------------------------- #
# Training (notebook section 5)
# --------------------------------------------------------------------------- #
def train_autoencoder(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = EPOCHS,
    lr: float = LEARNING_RATE,
    on_epoch: Callable[[int, int, float, float], None] | None = None,
):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "val_loss": []}
    best_val, best_weights = float("inf"), copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        # ---- training phase
        model.train()
        running = 0.0
        for noisy, clean in train_loader:
            noisy, clean = noisy.to(device), clean.to(device)
            optimizer.zero_grad()
            loss = criterion(model(noisy), clean)
            loss.backward()
            optimizer.step()
            running += loss.item() * noisy.size(0)
        train_loss = running / len(train_loader.dataset)

        # ---- validation phase
        model.eval()
        running = 0.0
        with torch.no_grad():
            for noisy, clean in val_loader:
                noisy, clean = noisy.to(device), clean.to(device)
                running += criterion(model(noisy), clean).item() * noisy.size(0)
        val_loss = running / len(val_loader.dataset)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val:                      # keep the best epoch (by val loss)
            best_val, best_weights = val_loss, copy.deepcopy(model.state_dict())

        print(f"Epoch [{epoch:02d}/{epochs:02d}] | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
        if on_epoch:
            on_epoch(epoch, epochs, train_loss, val_loss)

    model.load_state_dict(best_weights)
    return model, history


# --------------------------------------------------------------------------- #
# Evaluation (notebook section 6)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    sums = dict(noisy_mse=0.0, recon_mse=0.0, noisy_psnr=0.0, recon_psnr=0.0)
    n = 0
    for noisy, clean in loader:
        noisy, clean = noisy.to(device), clean.to(device)
        recon = model(noisy)
        noisy_mse = ((noisy - clean) ** 2).mean(dim=(1, 2, 3))
        recon_mse = ((recon - clean) ** 2).mean(dim=(1, 2, 3))
        sums["noisy_mse"] += noisy_mse.sum().item()
        sums["recon_mse"] += recon_mse.sum().item()
        sums["noisy_psnr"] += (10 * torch.log10(1.0 / (noisy_mse + 1e-10))).sum().item()
        sums["recon_psnr"] += (10 * torch.log10(1.0 / (recon_mse + 1e-10))).sum().item()
        n += clean.size(0)
    return {k: v / n for k, v in sums.items()}


# --------------------------------------------------------------------------- #
# Full pipeline (also called by the Streamlit app as a fallback)
# --------------------------------------------------------------------------- #
def run_training(
    latent_dims=(32, 64),
    epochs: int = EPOCHS,
    noise_factor: float = NOISE_FACTOR,
    out_dir: str | Path = "models",
    progress: Callable[[int, int, int, int, float, float], None] | None = None,
) -> dict:
    """
    progress(model_idx, n_models, epoch, epochs, train_loss, val_loss) is called
    after every epoch (used by the app to drive a progress bar).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    set_seed(SEED)
    train_loader, val_loader, test_loader = build_loaders(noise_factor)

    metrics, history = {}, {}
    for i, dim in enumerate(latent_dims):
        print(f"\nTraining Experiment {i + 1} (Latent Dim = {dim})...")
        torch.manual_seed(SEED)
        model = BasicAutoencoder(latent_dim=dim).to(device)

        def cb(ep, total, tr, va, _i=i):
            if progress:
                progress(_i, len(latent_dims), ep, total, tr, va)

        model, hist = train_autoencoder(
            model, train_loader, val_loader, device, epochs=epochs, on_epoch=cb
        )
        metrics[str(dim)] = evaluate_model(model, test_loader, device)
        history[str(dim)] = hist
        torch.save(model.state_dict(), out_dir / f"model_{dim}.pt")
        print(f"Saved {out_dir / f'model_{dim}.pt'}")

    meta = {"noise_factor": noise_factor, "epochs": epochs, "seed": SEED}
    (out_dir / "metrics.json").write_text(json.dumps({"meta": meta, "results": metrics}, indent=2))
    (out_dir / "history.json").write_text(json.dumps(history))

    # Summary table (same as the notebook)
    first = metrics[str(latent_dims[0])]
    print("\n" + "=" * 65)
    print(f"{'Model / Input':<28} | {'Test MSE (↓)':<15} | {'Test PSNR (↑)':<15}")
    print("-" * 65)
    print(f"{'Noisy Input (Before Model)':<28} | {first['noisy_mse']:<15.6f} | {first['noisy_psnr']:<12.2f} dB")
    for dim in latent_dims:
        m = metrics[str(dim)]
        print(f"{f'Autoencoder (Latent = {dim})':<28} | {m['recon_mse']:<15.6f} | {m['recon_psnr']:<12.2f} dB")
    print("=" * 65)
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the MNIST denoising autoencoders.")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--noise", type=float, default=NOISE_FACTOR, help="Gaussian noise sigma")
    ap.add_argument("--latent", type=int, nargs="+", default=[32, 64])
    ap.add_argument("--out", type=str, default="models")
    args = ap.parse_args()
    run_training(tuple(args.latent), args.epochs, args.noise, args.out)

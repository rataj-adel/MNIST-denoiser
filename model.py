"""
model.py
--------
Autoencoder architecture (identical to the notebook, so the notebook's
`model_32.pt` / `model_64.pt` state_dicts load without any change) plus the
small inference helpers used by the Streamlit app.

Everything that needs PyTorch lives here, so the UI code stays framework-free.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
WEIGHT_DIRS = [ROOT / "models", ROOT]          # where we look for model_XX.pt
DATA_DIR = ROOT / "data"                        # MNIST download location
LATENT_DIMS = (32, 64)


# --------------------------------------------------------------------------- #
# Architecture (copied 1:1 from the notebook, Section 4)
# --------------------------------------------------------------------------- #
class BasicAutoencoder(nn.Module):
    def __init__(self, latent_dim: int = 32):
        super().__init__()
        self.flatten = nn.Flatten()
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, latent_dim), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.ReLU(),
            nn.Linear(128, 256), nn.ReLU(),
            nn.Linear(256, 28 * 28), nn.Sigmoid(),
        )
        self.unflatten = nn.Unflatten(dim=1, unflattened_size=(1, 28, 28))

    def forward(self, x):
        x = self.flatten(x)
        latent = self.encoder(x)
        out = self.decoder(latent)
        return self.unflatten(out)


# --------------------------------------------------------------------------- #
# Weights handling
# --------------------------------------------------------------------------- #
def weights_path(latent_dim: int) -> Path | None:
    """Return the path of model_<latent_dim>.pt if it exists, else None."""
    for folder in WEIGHT_DIRS:
        p = folder / f"model_{latent_dim}.pt"
        if p.exists():
            return p
    return None


def available_models() -> list[int]:
    return [d for d in LATENT_DIMS if weights_path(d) is not None]


def load_model(latent_dim: int) -> nn.Module:
    path = weights_path(latent_dim)
    if path is None:
        raise FileNotFoundError(f"model_{latent_dim}.pt not found in {WEIGHT_DIRS}")
    model = BasicAutoencoder(latent_dim=latent_dim)
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


# --------------------------------------------------------------------------- #
# Inference (numpy in -> numpy out, batch friendly)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def denoise(model: nn.Module, imgs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    imgs : float32 array, shape (N, 28, 28), values in [0, 1]
    returns (reconstructed (N, 28, 28), latent codes (N, latent_dim))
    """
    x = torch.from_numpy(np.ascontiguousarray(imgs, dtype=np.float32)).unsqueeze(1)
    z = model.encoder(model.flatten(x))
    out = model.unflatten(model.decoder(z))
    return out[:, 0].numpy(), z.numpy()


# --------------------------------------------------------------------------- #
# MNIST test set (used for the sample picker / gallery / benchmark)
# --------------------------------------------------------------------------- #
def load_mnist_test() -> tuple[np.ndarray, np.ndarray]:
    """Returns (images uint8 (10000, 28, 28), labels (10000,))."""
    from torchvision import datasets

    ds = datasets.MNIST(root=str(DATA_DIR), train=False, download=True)
    return ds.data.numpy(), ds.targets.numpy()

"""Point clouds with known shape, delay embeddings, and landmark subsampling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def circle(n: int, noise: float = 0.0, rng=None, radius: float = 1.0) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    t = rng.uniform(0, 2 * np.pi, n)
    return radius * np.c_[np.cos(t), np.sin(t)] + noise * rng.normal(size=(n, 2))


def figure_eight(n: int, noise: float = 0.0, rng=None) -> np.ndarray:
    """Two unit circles touching at the origin."""
    rng = rng or np.random.default_rng(0)
    t = rng.uniform(0, 2 * np.pi, n)
    side = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    X = np.c_[side * (1 - np.cos(t)), np.sin(t)]
    return X + noise * rng.normal(size=(n, 2))


def sphere(n: int, noise: float = 0.0, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    X = rng.normal(size=(n, 3))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X + noise * rng.normal(size=(n, 3))


def torus(n: int, R: float = 2.0, r: float = 1.0, noise: float = 0.0, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    u, v = rng.uniform(0, 2 * np.pi, (2, n))
    X = np.c_[(R + r * np.cos(v)) * np.cos(u), (R + r * np.cos(v)) * np.sin(u), r * np.sin(v)]
    return X + noise * rng.normal(size=(n, 3))


def maxmin(X, k: int, start: int = 0) -> np.ndarray:
    """Greedy farthest-point landmarks: each new point is the one farthest from those chosen so far."""
    X = np.asarray(X, dtype=float)
    idx = [start]
    d = np.linalg.norm(X - X[start], axis=1)
    for _ in range(k - 1):
        i = int(np.argmax(d))
        idx.append(i)
        d = np.minimum(d, np.linalg.norm(X - X[i], axis=1))
    return np.array(idx)


def delay_embed(x, dim: int, tau: int) -> np.ndarray:
    """Takens: (x_t, x_{t+τ}, …, x_{t+(dim−1)τ}). For a generic τ this reconstructs the attractor's topology."""
    x = np.asarray(x, dtype=float)
    n = len(x) - (dim - 1) * tau
    return np.stack([x[i * tau : i * tau + n] for i in range(dim)], axis=1)


def lorenz(steps: int = 20000, dt: float = 0.01, sigma=10.0, rho=28.0, beta=8 / 3, x0=(1.0, 1.0, 1.0)) -> np.ndarray:
    """The Lorenz system by classical RK4. Returns the trajectory (steps × 3) after a 10-time-unit burn-in."""
    def f(s):
        x, y, z = s
        return np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z])

    s = np.array(x0, dtype=float)
    burn = int(10 / dt)
    out = np.empty((steps, 3))
    for i in range(burn + steps):
        k1 = f(s)
        k2 = f(s + dt / 2 * k1)
        k3 = f(s + dt / 2 * k2)
        k4 = f(s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if i >= burn:
            out[i - burn] = s
    return out


def key_west_tides(path=None) -> np.ndarray:
    """Hourly water level at Key West, 2024 (NOAA station 8724580), saved by project 19."""
    path = Path(path) if path else Path(__file__).resolve().parents[2] / "19-tide-predictor" / "data" / "8724580_hourly_2024.json"
    rows = json.loads(Path(path).read_text())["data"]
    v = np.array([float(r["v"]) if r["v"] not in ("", None) else np.nan for r in rows])
    # fill the rare gaps linearly so the delay vectors stay evenly spaced
    bad = np.isnan(v)
    if bad.any():
        v[bad] = np.interp(np.nonzero(bad)[0], np.nonzero(~bad)[0], v[~bad])
    return v


def mnist(split: str = "t10k", path=None):
    """MNIST images and labels, from the copy saved by project 01."""
    import gzip

    base = Path(path) if path else Path(__file__).resolve().parents[2] / "01-autodiff-engine" / "data"
    imgs = np.frombuffer(gzip.open(base / f"{split}-images-idx3-ubyte.gz").read(), np.uint8, offset=16)
    labels = np.frombuffer(gzip.open(base / f"{split}-labels-idx1-ubyte.gz").read(), np.uint8, offset=8)
    return imgs.reshape(-1, 28, 28), labels


def ink(image, threshold: int = 128) -> np.ndarray:
    """The pixel coordinates (row, column) of a digit's ink."""
    return np.argwhere(np.asarray(image) >= threshold).astype(float)


# On the integer grid, a unit square is born at 1 and dies at √2, so grid artifacts last at most √2 − 1 ≈ 0.41.
GRID_ARTIFACT = np.sqrt(2) - 1


def count_loops(points, min_length: float = 1.0, max_radius: float = 6.0) -> int:
    from .complex import rips
    from .homology import persistence

    d = persistence(rips(points, 2, max_radius=max_radius), True, 1).diagram(1)
    return int(((d[:, 1] - d[:, 0]) >= min_length).sum())

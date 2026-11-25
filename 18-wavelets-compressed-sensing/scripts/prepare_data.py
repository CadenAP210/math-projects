"""Build data/images.npz: the grayscale test images every script and the web page use.

  pagoda, dahlia  crops of scikit-learn's two sample photos (CC BY 2.0, see data/ATTRIBUTION.md)
  shapes          a synthetic piecewise-constant picture, the case Haar wavelets suit best
  digit           an MNIST test digit, already sparse in pixels (from project 01's download)

Each image is stored at 256 × 256 and, averaged over 4 × 4 blocks, at 64 × 64. Values are in [0, 1].
Pillow is used here only, to decode and resize the JPEGs; nothing else in the project needs it.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.datasets import load_sample_images

ROOT = Path(__file__).resolve().parent.parent
MNIST = ROOT.parent / "01-autodiff-engine" / "data" / "t10k-images-idx3-ubyte.gz"


def gray(rgb: np.ndarray) -> np.ndarray:
    return (rgb[..., :3] @ np.array([0.299, 0.587, 0.114])) / 255.0


def crop_resize(img: np.ndarray, box: tuple[int, int, int, int], size: int = 256) -> np.ndarray:
    pil = Image.fromarray(np.uint8(np.clip(img * 255 + 0.5, 0, 255)))
    pil = pil.crop(box).resize((size, size), Image.LANCZOS)
    return np.asarray(pil, dtype=np.float64) / 255.0


def block_mean(img: np.ndarray, f: int = 4) -> np.ndarray:
    n = img.shape[0] // f
    return img.reshape(n, f, n, f).mean(axis=(1, 3))


def shapes(n: int = 256) -> np.ndarray:
    """Flat regions with sharp edges: a disc, a tilted bar, an annulus and two rectangles on a dark ground."""
    y, x = np.mgrid[0:n, 0:n] / n
    img = np.full((n, n), 0.12)
    img[(x - 0.32) ** 2 + (y - 0.34) ** 2 < 0.19**2] = 0.85
    img[(np.abs((x - 0.68) * 0.8 + (y - 0.3) * 0.6) < 0.06) & (np.abs(-(x - 0.68) * 0.6 + (y - 0.3) * 0.8) < 0.22)] = 0.55
    r2 = (x - 0.66) ** 2 + (y - 0.72) ** 2
    img[(r2 < 0.2**2) & (r2 > 0.11**2)] = 0.7
    img[(x > 0.1) & (x < 0.42) & (y > 0.62) & (y < 0.9)] = 0.35
    img[(x > 0.18) & (x < 0.3) & (y > 0.7) & (y < 0.82)] = 1.0
    return img


def digit(index: int = 0) -> np.ndarray:
    with gzip.open(MNIST, "rb") as f:
        raw = np.frombuffer(f.read(), dtype=np.uint8, offset=16).reshape(-1, 28, 28)
    pil = Image.fromarray(np.pad(raw[index], 2)).resize((64, 64), Image.BILINEAR)
    return np.asarray(pil, dtype=np.float64) / 255.0


def main() -> None:
    photos = load_sample_images().images
    pagoda = crop_resize(gray(photos[0] / 1.0), (20, 10, 420, 410))
    dahlia = crop_resize(gray(photos[1] / 1.0), (125, 40, 485, 400))
    data = {}
    for name, img in {"pagoda": pagoda, "dahlia": dahlia, "shapes": shapes()}.items():
        data[f"{name}256"] = img.astype(np.float32)
        data[f"{name}64"] = block_mean(img).astype(np.float32)
    data["digit64"] = digit(0).astype(np.float32)
    out = ROOT / "data" / "images.npz"
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, **data)
    print(out, {k: v.shape for k, v in data.items()}, f"{out.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()

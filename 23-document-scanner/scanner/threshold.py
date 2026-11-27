"""Turning a straightened page into clean black-and-white or evenly lit greyscale.

A single global threshold fails on photos because the light falls off across the page: the ink in a bright
corner can be lighter than the paper in a shadowed one. Adaptive methods compare each pixel with its own
neighbourhood instead.
"""

from __future__ import annotations

import numpy as np

from . import filters as F


def integral(img: np.ndarray) -> np.ndarray:
    """Summed-area table with a zero row and column in front: S[y, x] = sum of img[:y, :x]. Any box sum is then
    four lookups, S[y1, x1] - S[y0, x1] - S[y1, x0] + S[y0, x0], whatever the box size."""
    S = np.zeros((img.shape[0] + 1, img.shape[1] + 1))
    S[1:, 1:] = np.cumsum(np.cumsum(img, 0), 1)
    return S


def box_mean(img: np.ndarray, block: int) -> np.ndarray:
    """Mean over a block x block window centred on each pixel, with the border replicated (as cv2.boxFilter
    does inside cv2.adaptiveThreshold)."""
    r = block // 2
    p = np.pad(np.asarray(img, float), r, mode="edge")
    S = integral(p)
    h, w = img.shape
    total = S[block : block + h, block : block + w] - S[:h, block : block + w] - S[block : block + h, :w] + S[:h, :w]
    return total / (block * block)


def adaptive_mean(img: np.ndarray, block: int = 31, c: float = 10.0, round_mean: bool = False) -> np.ndarray:
    """Pixel is white (True) where it is brighter than its local mean minus c.

    round_mean=True rounds the mean to an integer and c up to one, which is exactly what
    cv2.adaptiveThreshold(..., ADAPTIVE_THRESH_MEAN_C, THRESH_BINARY, block, c) does on 8-bit input.
    """
    m = box_mean(img, block)
    if round_mean:
        m = np.floor(m + 0.5)
        c = float(np.ceil(c))
    return np.asarray(img, float) > m - c


def adaptive_gaussian(img: np.ndarray, block: int = 31, c: float = 10.0) -> np.ndarray:
    """Like adaptive_mean, but the neighbourhood is Gaussian weighted (sigma chosen the way OpenCV does for a
    block-sized kernel), so nearby pixels count more than far ones."""
    sigma = 0.3 * ((block - 1) * 0.5 - 1) + 0.8
    g = F.gaussian_kernel(sigma, block)
    m = F.separable(img, g, g, border="replicate")
    return np.asarray(img, float) > m - c


def sauvola(img: np.ndarray, block: int = 31, k: float = 0.2, R: float = 128.0) -> np.ndarray:
    """Sauvola's threshold T = m (1 + k (s / R - 1)), m and s the local mean and standard deviation.

    On blank paper s is small, so T drops well below m and faint smudges stay white; across ink, s is large and
    T moves up towards m, so strokes stay solid. Both statistics come from two summed-area tables.
    """
    x = np.asarray(img, float)
    m = box_mean(x, block)
    m2 = box_mean(x * x, block)
    s = np.sqrt(np.maximum(m2 - m * m, 0))
    return x > m * (1 + k * (s / R - 1))


def max_filter(img: np.ndarray, size: int) -> np.ndarray:
    """Grey-level dilation with a size x size square, done as a row pass then a column pass."""
    from numpy.lib.stride_tricks import sliding_window_view

    r = size // 2
    p = np.pad(img, ((0, 0), (r, r)), mode="edge")
    rows = sliding_window_view(p, size, axis=1).max(-1)
    p = np.pad(rows, ((r, r), (0, 0)), mode="edge")
    return sliding_window_view(p, size, axis=0).max(-1)


def background(gray: np.ndarray, size: int | None = None) -> np.ndarray:
    """Estimate the paper's brightness everywhere, with the ink removed.

    A morphological closing does it: a local maximum (dilation) wipes out dark strokes narrower than the
    window, and a local minimum of the same size (erosion) then undoes the maximum's upward bias where the
    light changes steeply. A blur smooths the blocky result. The work is done on a quarter-size copy, since
    the lighting varies slowly.
    """
    h, w = gray.shape
    small = F.resize(gray, 0.25)
    size = size or max(5, (int(min(h, w) * 0.25 * 0.04)) | 1)
    closed = -max_filter(-max_filter(small, size), size)
    bg = F.gaussian_blur(closed, size / 2)
    ys = (np.arange(h) + 0.5) * (small.shape[0] / h) - 0.5
    xs = (np.arange(w) + 0.5) * (small.shape[1] / w) - 0.5
    from .warp import bilinear

    gx, gy = np.meshgrid(xs, ys)
    return np.maximum(bilinear(bg, gx, gy), 1.0)


def flatten(gray: np.ndarray) -> np.ndarray:
    """Divide out the lighting so paper comes out white (255) everywhere, then stretch so the darkest ink is
    near black."""
    flat = np.clip(np.asarray(gray, float) / background(gray) * 255.0, 0, 255)
    lo = np.percentile(flat, 0.5)
    return np.clip((flat - lo) / max(255 - lo, 1) * 255, 0, 255)


def enhance_color(rgb: np.ndarray) -> np.ndarray:
    """Colour version of flatten. Each channel is divided by its own lighting estimate, which also removes a
    colour cast: paper lit by bluish daylight has a higher blue background, so blue is scaled down more and the
    paper comes out neutral white. Ink colours keep their hue relative to the paper."""
    rgb = np.asarray(rgb, float)
    out = np.stack([np.clip(rgb[..., c] / background(rgb[..., c]) * 255.0, 0, 255) for c in range(3)], -1)
    lo = np.percentile(F.to_gray(out), 0.5)
    return np.clip((out - lo) / max(255 - lo, 1) * 255, 0, 255)


def otsu(gray: np.ndarray) -> float:
    """Global threshold that maximises the between-class variance of the histogram (for comparison)."""
    hist = np.bincount(np.clip(np.asarray(gray).astype(int), 0, 255).ravel(), minlength=256).astype(float)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu_t * omega - mu) ** 2 / (omega * (1 - omega))
    return float(np.nanargmax(sigma_b))


def scan_bw(gray: np.ndarray, method: str = "sauvola", block: int | None = None) -> np.ndarray:
    """Black-and-white scan: flatten the lighting, then threshold. Returns 0 (ink) / 255 (paper)."""
    flat = flatten(gray)
    block = block or max(15, (int(min(gray.shape) / 40)) | 1)
    if method == "mean":
        white = adaptive_mean(flat, block, 10)
    elif method == "gaussian":
        white = adaptive_gaussian(flat, block, 10)
    elif method == "otsu":
        white = flat > otsu(flat)
    else:
        white = sauvola(flat, block, 0.2, 128)
    # Edge cleanup, as flatbed scanners do: the outline sits on the paper's boundary, so the outermost few
    # pixels can hold a sliver of table or the page's own shadow, which would print as a black dashed frame.
    m = max(2, int(round(0.006 * max(gray.shape))))
    white[:m] = white[-m:] = True
    white[:, :m] = white[:, -m:] = True
    return np.where(white, 255.0, 0.0)

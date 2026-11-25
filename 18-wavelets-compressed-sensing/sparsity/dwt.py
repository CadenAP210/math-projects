"""The periodic orthogonal discrete wavelet transform in one and two dimensions.

One level splits a signal of even length N into N/2 averages and N/2 details:

    a_n = Σ_k h_k x_{(2n+k) mod N},    d_n = Σ_k g_k x_{(2n+k) mod N}.

Stacked as rows, the 2-shifted copies of h and g form an N × N matrix whose rows are orthonormal, so the
inverse is the transpose: x_{2n+k} += a_n h_k + d_n g_k. The multilevel transform repeats the split on the
averages. In two dimensions each level transforms every row and then every column of the current
low-pass block, and the coefficients are stored in place (Mallat's pyramid): the coarsest averages in the top
left corner, then the details of each level in the three blocks around it.

Everything is vectorized over the other axes, so a whole image is one gather and one matrix product per level.
"""

from __future__ import annotations

import numpy as np

from . import filters


def _index(n: int, length: int) -> np.ndarray:
    return (2 * np.arange(n // 2)[:, None] + np.arange(length)[None, :]) % n


def analysis(x: np.ndarray, h: np.ndarray, axis: int = -1) -> tuple[np.ndarray, np.ndarray]:
    """One level along `axis`: returns (averages, details), each half as long."""
    x = np.moveaxis(np.asarray(x, dtype=float), axis, -1)
    n = x.shape[-1]
    if n % 2:
        raise ValueError("the length along the transform axis must be even")
    windows = x[..., _index(n, len(h))]
    a = windows @ h
    d = windows @ filters.highpass(h)
    return np.moveaxis(a, -1, axis), np.moveaxis(d, -1, axis)


def synthesis(a: np.ndarray, d: np.ndarray, h: np.ndarray, axis: int = -1) -> np.ndarray:
    """The inverse (and transpose) of `analysis`."""
    a = np.moveaxis(np.asarray(a, dtype=float), axis, -1)
    d = np.moveaxis(np.asarray(d, dtype=float), axis, -1)
    n = 2 * a.shape[-1]
    g = filters.highpass(h)
    idx = _index(n, len(h))
    x = np.zeros(a.shape[:-1] + (n,))
    for k in range(len(h)):
        # For a fixed tap k the targets (2j + k) mod n are distinct, so a plain += is safe.
        x[..., idx[:, k]] += a * h[k] + d * g[k]
    return np.moveaxis(x, -1, axis)


def max_levels(n: int, h: np.ndarray) -> int:
    """Levels possible while every stage is at least as long as the filter (so the wrap-around never
    folds a filter onto itself, which would break orthogonality)."""
    levels = 0
    while n % 2 == 0 and n >= max(2, len(h)):
        n //= 2
        levels += 1
    return levels


def _check_levels(n: int, h: np.ndarray, levels: int | None) -> int:
    top = max_levels(n, h)
    if levels is None:
        return top
    if not 0 <= levels <= top:
        raise ValueError(f"at most {top} levels fit a length of {n} with a {len(h)}-tap filter")
    return levels


def wavedec(x: np.ndarray, h: np.ndarray, levels: int | None = None) -> np.ndarray:
    """Multilevel 1D transform along the last axis. Layout: [a_J | d_J | d_{J−1} | … | d_1]."""
    out = np.array(x, dtype=float)
    n = out.shape[-1]
    levels = _check_levels(n, h, levels)
    for _ in range(levels):
        a, d = analysis(out[..., :n], h)
        out[..., : n // 2] = a
        out[..., n // 2 : n] = d
        n //= 2
    return out


def waverec(c: np.ndarray, h: np.ndarray, levels: int | None = None) -> np.ndarray:
    out = np.array(c, dtype=float)
    N = out.shape[-1]
    levels = _check_levels(N, h, levels)
    n = N >> levels
    for _ in range(levels):
        out[..., : 2 * n] = synthesis(out[..., :n], out[..., n : 2 * n], h)
        n *= 2
    return out


def wavedec2(img: np.ndarray, h: np.ndarray, levels: int | None = None) -> np.ndarray:
    """Multilevel 2D transform of a square or rectangular image (both sides divisible by 2^levels)."""
    out = np.array(img, dtype=float)
    r, c = out.shape[-2:]
    levels = _check_levels(min(r, c), h, levels)
    for _ in range(levels):
        block = out[..., :r, :c]
        a, d = analysis(block, h, axis=-1)
        block = np.concatenate([a, d], axis=-1)
        a, d = analysis(block, h, axis=-2)
        out[..., :r, :c] = np.concatenate([a, d], axis=-2)
        r //= 2
        c //= 2
    return out


def waverec2(coeffs: np.ndarray, h: np.ndarray, levels: int | None = None) -> np.ndarray:
    out = np.array(coeffs, dtype=float)
    R, C = out.shape[-2:]
    levels = _check_levels(min(R, C), h, levels)
    r, c = R >> levels, C >> levels
    for _ in range(levels):
        r2, c2 = 2 * r, 2 * c
        block = out[..., :r2, :c2]
        block = synthesis(block[..., :r, :], block[..., r:, :], h, axis=-2)
        out[..., :r2, :c2] = synthesis(block[..., :c], block[..., c:], h, axis=-1)
        r, c = r2, c2
    return out


def subbands(shape: tuple[int, int], levels: int) -> list[dict]:
    """Where each subband sits in the pyramid layout: name, level, and its row/column slices."""
    R, C = shape
    bands = []
    r, c = R, C
    for level in range(1, levels + 1):
        r2, c2 = r // 2, c // 2
        bands.append({"name": "HL", "level": level, "rows": (0, r2), "cols": (c2, c)})
        bands.append({"name": "LH", "level": level, "rows": (r2, r), "cols": (0, c2)})
        bands.append({"name": "HH", "level": level, "rows": (r2, r), "cols": (c2, c)})
        r, c = r2, c2
    bands.append({"name": "LL", "level": levels, "rows": (0, r), "cols": (0, c)})
    return bands


def coarse_mask(shape: tuple[int, int], levels: int) -> np.ndarray:
    """True on the coarsest averages (the LL block), which hold the image's mean brightness and are never
    thresholded away."""
    m = np.zeros(shape, dtype=bool)
    m[: shape[0] >> levels, : shape[1] >> levels] = True
    return m


def matrix(n: int, h: np.ndarray, levels: int | None = None) -> np.ndarray:
    """The transform as an explicit n × n matrix (for tests and small demonstrations)."""
    return wavedec(np.eye(n), h, levels).T

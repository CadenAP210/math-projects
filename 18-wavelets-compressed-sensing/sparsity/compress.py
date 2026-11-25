"""Wavelet compression by keeping the largest coefficients.

Because the transform is orthonormal, ‖x − x̂‖² equals the sum of squares of the coefficients that were dropped
(Parseval). Keeping the k largest in magnitude is therefore the best possible k-term approximation in this
basis, and the error of any compression level can be read straight off the sorted coefficients.
"""

from __future__ import annotations

import numpy as np

from . import dwt, filters


def psnr(reference: np.ndarray, approx: np.ndarray, peak: float = 1.0) -> float:
    mse = float(np.mean((np.asarray(reference, float) - np.asarray(approx, float)) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(peak**2 / mse)


def keep_largest(coeffs: np.ndarray, count: int, protect: np.ndarray | None = None) -> np.ndarray:
    """Zero every coefficient except the `count` largest in magnitude. Protected entries (the coarse averages)
    are always kept and count towards the total."""
    flat = coeffs.ravel()
    keep = np.zeros(flat.size, dtype=bool)
    if protect is not None:
        keep |= protect.ravel()
    remaining = count - int(keep.sum())
    if remaining > 0:
        candidates = np.flatnonzero(~keep)
        order = np.argsort(-np.abs(flat[candidates]), kind="stable")
        keep[candidates[order[:remaining]]] = True
    return np.where(keep, flat, 0.0).reshape(coeffs.shape)


def compress(img: np.ndarray, wavelet: str, fraction: float, levels: int | None = None) -> dict:
    h = filters.get(wavelet)
    levels = dwt.max_levels(min(img.shape), h) if levels is None else levels
    c = dwt.wavedec2(img, h, levels)
    count = max(1, int(round(fraction * img.size)))
    kept = keep_largest(c, count, dwt.coarse_mask(img.shape, levels))
    rec = dwt.waverec2(kept, h, levels)
    return {"coeffs": c, "kept": kept, "image": rec, "count": count, "levels": levels, "psnr": psnr(img, rec)}


def psnr_curve(img: np.ndarray, wavelet: str, fractions: np.ndarray, levels: int | None = None) -> np.ndarray:
    """PSNR at each kept fraction, from one sort of the coefficients (Parseval makes the error a tail sum)."""
    h = filters.get(wavelet)
    levels = dwt.max_levels(min(img.shape), h) if levels is None else levels
    c = dwt.wavedec2(img, h, levels)
    protect = dwt.coarse_mask(img.shape, levels).ravel()
    free = np.sort(np.abs(c.ravel()[~protect]))[::-1] ** 2
    tail = np.concatenate([np.cumsum(free[::-1])[::-1], [0.0]])  # tail[j] = energy beyond the j largest
    out = []
    for f in fractions:
        j = int(np.clip(round(f * img.size) - protect.sum(), 0, free.size))
        mse = tail[j] / img.size
        out.append(np.inf if mse <= 0 else 10 * np.log10(1.0 / mse))
    return np.array(out)


def magnitude_decay(values: np.ndarray) -> np.ndarray:
    """Magnitudes sorted largest first, divided by the largest."""
    v = np.sort(np.abs(np.ravel(values)))[::-1]
    return v / v[0]


def energy_in_largest(values: np.ndarray, fraction: float) -> float:
    """Share of the total energy (sum of squares) held by the largest `fraction` of entries."""
    v = np.sort(np.ravel(values) ** 2)[::-1]
    k = max(1, int(round(fraction * v.size)))
    return float(v[:k].sum() / v.sum())

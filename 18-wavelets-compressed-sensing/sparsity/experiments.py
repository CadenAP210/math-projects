"""The experiments behind the figures: the phase transition, and images recovered from few measurements."""

from __future__ import annotations

from math import sqrt

import numpy as np

from . import camera, cs, dwt, filters


# ---------------------------------------------------------------- phase transition


def batched_recover(A: np.ndarray, y: np.ndarray, lam_ratio=1e-4, stages=8, iters=300, tol=1e-7) -> np.ndarray:
    """cs.recover for a stack of independent problems A[t] x = y[t], run together so NumPy does the looping."""
    T, m, n = A.shape
    At = np.transpose(A, (0, 2, 1))
    L = 1.01 * np.linalg.norm(A, ord=2, axis=(1, 2)) ** 2
    lam_top = np.abs(np.einsum("tnm,tm->tn", At, y)).max(axis=1)
    x = np.zeros((T, n))
    for s in np.geomspace(1.0, lam_ratio, stages):
        thresh = (s * lam_top / L)[:, None]
        z, xk, t = x.copy(), x.copy(), 1.0
        for _ in range(iters):
            g = np.einsum("tnm,tm->tn", At, np.einsum("tmn,tn->tm", A, z) - y)
            x_new = cs.soft(z - g / L[:, None], thresh)
            t_new = (1 + sqrt(1 + 4 * t * t)) / 2
            z = x_new + ((t - 1) / t_new) * (x_new - xk)
            change = np.linalg.norm(x_new - xk, axis=1).max()
            xk, t = x_new, t_new
            if change <= tol * max(1.0, np.abs(xk).max()):
                break
        x = xk
    return np.stack([cs.debias(A[i], y[i], x[i]) for i in range(T)])


def sparse_vectors(T: int, n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    x = np.zeros((T, n))
    for t in range(T):
        x[t, rng.choice(n, size=k, replace=False)] = rng.normal(size=k)
    return x


def phase_transition(n: int, deltas, rhos, trials: int, seed: int = 0, tol: float = 1e-3, progress=None) -> np.ndarray:
    """Success rate of L1 recovery at each (δ = m/n, ρ = k/m). Success means relative error below `tol`."""
    rng = np.random.default_rng(seed)
    out = np.zeros((len(rhos), len(deltas)))
    for j, delta in enumerate(deltas):
        m = max(1, int(round(delta * n)))
        for i, rho in enumerate(rhos):
            k = max(1, int(round(rho * m)))
            A = rng.normal(size=(trials, m, n))
            A /= np.linalg.norm(A, axis=1, keepdims=True)
            x = sparse_vectors(trials, n, k, rng)
            y = np.einsum("tmn,tn->tm", A, x)
            xr = batched_recover(A, y)
            err = np.linalg.norm(xr - x, axis=1) / np.linalg.norm(x, axis=1)
            out[i, j] = float(np.mean(err < tol))
        if progress:
            progress(j + 1, len(deltas))
    return out


def rip_spread(m: int, n: int, k: int, draws: int, seed: int = 0) -> np.ndarray:
    """‖A_S‖ restricted isometry check: for random supports S of size k, the extreme squared singular values of
    the m × k submatrix. RIP asks that they all stay within [1 − δ, 1 + δ]."""
    rng = np.random.default_rng(seed)
    A = cs.gaussian(m, n, rng)
    out = []
    for _ in range(draws):
        s = np.linalg.svd(A[:, rng.choice(n, size=k, replace=False)], compute_uv=False) ** 2
        out.append((s.min(), s.max()))
    return np.array(out)


# ---------------------------------------------------------------- images


def wavelet_operator(measure: cs.Operator, shape, wavelet: str, levels: int | None = None):
    h = filters.get(wavelet)
    levels = dwt.max_levels(min(shape), h) if levels is None else levels
    synth = lambda c: dwt.waverec2(c.reshape(shape), h, levels).ravel()
    analyze = lambda x: dwt.wavedec2(x.reshape(shape), h, levels).ravel()
    weights = (~dwt.coarse_mask(shape, levels)).ravel().astype(float)
    return cs.Composed(measure, synth, analyze), weights, levels


KINDS = ("multilevel", "random", "gaussian", "lowpass")


def measurement_operator(kind: str, side: int, m: int, seed: int) -> cs.Operator:
    """`gaussian` is a dense matrix; the others are single-pixel camera pattern choices (see camera.py)."""
    if kind == "gaussian":
        return cs.Dense(cs.gaussian(m, side * side, np.random.default_rng(seed)))
    return camera.SinglePixelCamera(side, m, kind, seed=seed)


def recover_image(
    img: np.ndarray,
    fraction: float,
    wavelet: str = "d4",
    kind: str = "multilevel",
    noise: float = 0.0,
    lam_ratio: float = 1e-3,
    iters: int = 400,
    fast: bool = True,
    seed: int = 0,
    every: int = 0,
    record: bool = False,
) -> dict:
    """Measure a square image with m = fraction·n patterns and recover it by L1 in the wavelet domain.

    `noise` is the standard deviation of Gaussian noise added to each measurement, relative to the RMS
    measurement. λ = lam_ratio·‖Aᵀy‖_∞ over the penalized (non-coarse) coefficients. `lowpass` is not solved
    by L1 at all: its answer is the linear one, so it shows what compressed sensing has to beat.
    """
    side = img.shape[0]
    n = img.size
    m = max(1, int(round(fraction * n)))
    measure = measurement_operator(kind, side, m, seed)
    rng = np.random.default_rng(seed + 1)
    y = measure.matvec(img.ravel().astype(float))
    if noise > 0:
        y = y + noise * np.sqrt(np.mean(y**2)) * rng.normal(size=m)
    linear = linear_image(measure, y, img.shape)
    out = {"m": m, "y": y, "linear": linear, "operator": measure}
    if kind == "lowpass":
        out.update(image=linear, coeffs=None, lam=0.0, iterations=0, objective=[], snapshots=[])
        return out
    op, weights, levels = wavelet_operator(measure, img.shape, wavelet)
    lam = lam_ratio * cs.lam_max(op, y, weights)
    result = cs.ista(op, y, lam, iters, weights=weights, fast=fast, record=record, every=every)
    h = filters.get(wavelet)
    to_img = lambda c: dwt.waverec2(c.reshape(img.shape), h, levels)
    out.update(
        image=to_img(result.x),
        coeffs=result.x.reshape(img.shape),
        lam=lam,
        iterations=result.iterations,
        objective=result.objective,
        snapshots=[to_img(c) for c in result.snapshots],
    )
    return out


def linear_image(measure: cs.Operator, y: np.ndarray, shape) -> np.ndarray:
    """The minimum-norm image A⁺y, which treats everything unmeasured as zero."""
    if isinstance(measure, camera.SinglePixelCamera):
        return measure.linear(y)
    return np.linalg.lstsq(measure.A, y, rcond=None)[0].reshape(shape)

"""What the page calls. Every function takes JSON-able keyword arguments and returns JSON-able data.

Images travel as base64 strings of raw bytes (one byte per pixel, row by row), which the page writes straight
into canvas ImageData.
"""

from __future__ import annotations

import base64
import json
import time
from math import sqrt
from pathlib import Path

import numpy as np

from sparsity import camera, compress, cs, dwt, experiments, filters

ROOT = Path(__file__).resolve().parent.parent
_IMAGES: dict[str, np.ndarray] = {}
_CAMERA: dict = {}


def _images():
    if not _IMAGES:
        with np.load(ROOT / "data" / "images.npz") as d:
            _IMAGES.update({k: d[k].astype(float) for k in d.files})
        _IMAGES["dahlia128"] = _IMAGES["dahlia256"].reshape(128, 2, 128, 2).mean(axis=(1, 3))
        _IMAGES["pagoda128"] = _IMAGES["pagoda256"].reshape(128, 2, 128, 2).mean(axis=(1, 3))
        _IMAGES["shapes128"] = _IMAGES["shapes256"].reshape(128, 2, 128, 2).mean(axis=(1, 3))
        digit = _IMAGES["digit64"]
        _IMAGES["digit128"] = np.kron(digit, np.ones((2, 2)))
    return _IMAGES


def _img(name: str, size: int) -> np.ndarray:
    key = f"{name}{size}"
    imgs = _images()
    if key not in imgs:
        raise ValueError(f"no image {key}")
    return imgs[key]


def _b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.uint8).tobytes()).decode("ascii")


def _gray(img: np.ndarray) -> str:
    return _b64(np.clip(np.round(img * 255), 0, 255))


def _signed(img: np.ndarray, percentile: float = 100.0) -> str:
    """A signed field mapped to 0..255 with zero at 128 (the page colours the two sides). Values beyond the given
    percentile of |img| saturate, so a few outliers don't wash out the rest."""
    peak = float(np.percentile(np.abs(img), percentile)) or float(np.abs(img).max()) or 1.0
    return _b64(np.clip(np.round(128 + 127 * img / peak), 0, 255))


def _psnr(a, b):
    """PSNR in dB, or None (shown as "exact") above 100 dB, where the only error left is float32 rounding in the
    stored images."""
    p = compress.psnr(a, b)
    return None if not np.isfinite(p) or p > 100 else round(float(p), 2)


def warm():
    _images()
    dwt.wavedec2(np.zeros((64, 64)), filters.get("d4"))
    return {"ok": True}


# ------------------------------------------------------------------------------------------------- hero


def camera_start(image: str = "dahlia", size: int = 128, percent: float = 25.0, strategy: str = "multilevel",
                 noise: float = 0.0, wavelet: str = "d4", lam_ratio: float | None = None, seed: int = 0):
    """Take the measurements and set up FISTA. Returns everything the page draws before solving starts."""
    t0 = time.perf_counter()
    img = _img(image, size)
    n = img.size
    m = max(1, int(round(percent / 100 * n)))
    cam = camera.SinglePixelCamera(size, m, strategy, seed=seed)
    rng = np.random.default_rng(seed + 1)
    y = cam.matvec(img.ravel())
    if noise > 0:
        y = y + noise / 100 * np.sqrt(np.mean(y**2)) * rng.normal(size=m)
    linear = cam.linear(y)
    if lam_ratio is None:
        lam_ratio = 1e-3 if noise == 0 else min(3e-2, 1e-3 + 0.2 * noise / 100)
    op, weights, levels = experiments.wavelet_operator(cam, img.shape, wavelet)
    lam = lam_ratio * cs.lam_max(op, y, weights)
    L = op.norm_squared()
    x = np.zeros(n)
    _CAMERA.clear()
    _CAMERA.update(img=img, op=op, y=y, lam=lam, L=L, thresh=lam / L * weights, x=x, z=x.copy(), t=1.0, k=0,
                   h=filters.get(wavelet), levels=levels, weights=weights, fast=True)
    # A handful of the patterns actually shown, for the mirror-array strip.
    shown = [cam.pattern(i) for i in rng.choice(m, size=min(6, m), replace=False)]
    return {
        "size": size, "m": m, "n": n, "image": _gray(img), "linear": _gray(linear), "linear_psnr": _psnr(img, linear),
        "mask": _b64(cam.mask() * 255), "patterns": [_b64((p > 0) * 255) for p in shown],
        "lam": lam, "ms": round(1000 * (time.perf_counter() - t0), 1),
    }


def camera_step(iters: int = 10, fast: bool = True):
    """Advance the solver `iters` iterations of FISTA (or ISTA) and return the current picture."""
    s = _CAMERA
    if not s:
        raise ValueError("call camera_start first")
    t0 = time.perf_counter()
    op, y, L, thresh = s["op"], s["y"], s["L"], s["thresh"]
    x, z, t = s["x"], s["z"], s["t"]
    for _ in range(int(iters)):
        base = z if fast else x
        x_new = cs.soft(base - op.rmatvec(op.matvec(base) - y) / L, thresh)
        if fast:
            t_new = (1 + sqrt(1 + 4 * t * t)) / 2
            z = x_new + ((t - 1) / t_new) * (x_new - x)
            t = t_new
        x = x_new
    s.update(x=x, z=z, t=t, k=s["k"] + int(iters))
    img = dwt.waverec2(x.reshape(s["img"].shape), s["h"], s["levels"])
    r = op.matvec(x) - y
    return {
        "k": s["k"], "image": _gray(img), "psnr": _psnr(s["img"], img),
        "objective": float(0.5 * r @ r + s["lam"] * np.sum(s["weights"] * np.abs(x))),
        "nonzero": int(np.count_nonzero(x)), "ms": round(1000 * (time.perf_counter() - t0), 1),
    }


# ------------------------------------------------------------------------------------------------- wavelets


def _pyramid_view(c: np.ndarray, levels: int) -> np.ndarray:
    """Log magnitude of each coefficient, normalized within its own subband so every level is visible."""
    out = np.zeros_like(c)
    for b in dwt.subbands(c.shape, levels):
        (r0, r1), (c0, c1) = b["rows"], b["cols"]
        block = np.abs(c[r0:r1, c0:c1])
        top = block.max()
        if top > 0:
            out[r0:r1, c0:c1] = np.clip(1 + np.log10(block / top + 1e-12) / 3, 0, 1)
    return out


def compress_image(image: str = "pagoda", wavelet: str = "d4", percent: float = 5.0, size: int = 256):
    t0 = time.perf_counter()
    img = _img(image, size)
    r = compress.compress(img, wavelet, percent / 100)
    c, kept, levels = r["coeffs"], r["kept"], r["levels"]
    detail = c[~dwt.coarse_mask(c.shape, levels)]
    bins = np.linspace(-1, 1, 81)
    pix_hist = np.histogram(img.ravel() * 2 - 1, bins=bins)[0]
    det_hist = np.histogram(detail / np.abs(detail).max(), bins=bins)[0]
    return {
        "size": size,
        "image": _gray(img),
        "approx": _gray(r["image"]),
        "error": _signed(img - r["image"], 99.5),
        "pyramid": _gray(_pyramid_view(c, levels)),
        "kept": _b64((kept != 0) * 255),
        "count": int(np.count_nonzero(kept)),
        "total": int(img.size),
        "psnr": _psnr(img, r["image"]),
        "levels": levels,
        "bands": dwt.subbands(c.shape, levels),
        "energy_kept": float((kept**2).sum() / (c**2).sum()),
        "pixel_hist": pix_hist.tolist(),
        "detail_hist": det_hist.tolist(),
        "curve": {w: [_psnr_or_cap(v) for v in compress.psnr_curve(img, w, np.geomspace(0.002, 0.5, 30))]
                  for w in filters.WAVELETS},
        "curve_fractions": np.geomspace(0.002, 0.5, 30).tolist(),
        "ms": round(1000 * (time.perf_counter() - t0), 1),
    }


def _psnr_or_cap(v):
    return 99.0 if not np.isfinite(v) else round(float(min(v, 99.0)), 2)


def basis(wavelet: str = "d4", row: int = 0, col: int = 0, size: int = 256):
    """The basis image belonging to one coefficient: the inverse transform of a single 1."""
    h = filters.get(wavelet)
    levels = dwt.max_levels(size, h)
    e = np.zeros((size, size))
    e[int(row), int(col)] = 1.0
    b = dwt.waverec2(e, h, levels)
    band = next(bd for bd in dwt.subbands((size, size), levels)
                if bd["rows"][0] <= row < bd["rows"][1] and bd["cols"][0] <= col < bd["cols"][1])
    return {"image": _signed(b), "band": band["name"], "level": band["level"]}


def wavelet_shapes(wavelet: str = "d4", n: int = 1024):
    """φ and ψ drawn by the cascade: invert one coarse coefficient of a long signal. Each is cropped to its own
    support, which is [0, 2p − 1] for a filter of 2p taps, and sampled on that interval."""
    h = filters.get(wavelet)
    levels = dwt.max_levels(n, h) - 1
    coarse = n >> levels
    out = {"taps": h.tolist(), "highpass": filters.highpass(h).tolist(), "support": len(h) - 1}
    for key, index in (("phi", coarse // 2), ("psi", coarse + coarse // 2)):
        e = np.zeros(n)
        e[index] = 1.0
        f = dwt.waverec(e, h, levels) * sqrt(1 << levels)
        nz = np.flatnonzero(np.abs(f) > 1e-12)
        start = (coarse // 2) << levels  # both functions start at the same sample
        width = (len(h) - 1) << levels
        seg = np.roll(f, -start)[: width + 1] if nz.size else f[: width + 1]
        out[key] = seg.tolist()
    return out


# ------------------------------------------------------------------------------------------------- vectors


def vector_trial(delta: float = 0.4, rho: float = 0.25, n: int = 200, trials: int = 20, seed: int = 0):
    """One cell of the phase diagram, solved live: `trials` random problems at m = δn, k = ρm, plus the details
    of the first one (true vector, L1 answer, least-squares answer, ISTA and FISTA convergence)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    m = max(1, int(round(delta * n)))
    k = max(1, min(m, int(round(rho * m))))
    A = rng.normal(size=(trials, m, n))
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    x = experiments.sparse_vectors(trials, n, k, rng)
    y = np.einsum("tmn,tn->tm", A, x)
    xr = experiments.batched_recover(A, y)
    err = np.linalg.norm(xr - x, axis=1) / np.linalg.norm(x, axis=1)
    A0, x0, y0 = A[0], x[0], y[0]
    ls = cs.min_norm(A0, y0)
    op = cs.Dense(A0)
    lam = 0.02 * cs.lam_max(op, y0)
    ref = cs.ista(op, y0, lam, 6000, fast=True, tol=1e-14)
    F = cs.objective(op, y0, ref.x, lam)
    slow = cs.ista(op, y0, lam, 300, record=True).objective
    fastc = cs.ista(op, y0, lam, 300, fast=True, record=True).objective
    gap = lambda v: [max((f - F) / F, 1e-16) for f in v]
    return {
        "m": m, "k": k, "n": n, "trials": trials,
        "success": int(np.sum(err < 1e-3)), "errors": err.tolist(),
        "truth": x0.tolist(), "l1": xr[0].tolist(), "least_squares": ls.tolist(),
        "l1_error": float(err[0]), "ls_error": float(np.linalg.norm(ls - x0) / np.linalg.norm(x0)),
        "ista": gap(slow), "fista": gap(fastc),
        # Proven bounds, relative to F*, from x0 = 0: ISTA L‖x*‖²/2k, FISTA 2L‖x*‖²/(k+1)².
        "bound_scale": float(op.norm_squared() * (ref.x @ ref.x) / F),
        "theory_rho": float(cs.transition_curve(np.array([delta]))[0]),
        "ms": round(1000 * (time.perf_counter() - t0), 1),
    }


def dispatch(fn: str, args_json: str) -> str:
    args = json.loads(args_json or "{}")
    return json.dumps(globals()[fn](**args), allow_nan=False)

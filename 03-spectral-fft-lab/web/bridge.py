"""The page's entry points. Every number the page shows comes from the spectral package through here."""

from __future__ import annotations

import base64
import json
import time

import numpy as np

from spectral import audio as A
from spectral import diff as D
from spectral import fft as F
from spectral.ks import KS
from spectral.ns import NS2D

STATE: dict = {}


def _b64(a: np.ndarray, lo: float, hi: float) -> str:
    """Quantise to bytes over [lo, hi] for cheap transfer of whole fields."""
    q = np.clip((a - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode()


def warm() -> dict:
    t = time.perf_counter()
    F.fft(np.ones(256))
    return {"ms": (time.perf_counter() - t) * 1000}


# --------------------------------------------------------------------------- Kuramoto–Sivashinsky


def ks_start(length: float = 32 * np.pi, n: int = 128, seed: int = 0, eps: float = 1e-6, h: float = 0.25) -> dict:
    ks = KS(n, length)
    if seed == 0:
        v = ks.initial("kassam")
    else:
        v = ks.initial("random", seed)
    rng = np.random.default_rng(seed + 99)
    d = rng.standard_normal(n)
    d -= d.mean()
    twin = v + F.fft(eps * d / np.linalg.norm(d) * np.sqrt(n))
    STATE["ks"] = {"ks": ks, "v": np.stack([v, twin]), "t": 0.0, "h": h, "eps": eps,
                   "coef": ks.etdrk4_coefficients(h), "log": 0.0, "sep0": None}
    u = F.ifft(STATE["ks"]["v"]).real
    return {"n": n, "length": length, "u": u[0].round(4).tolist(), "t": 0.0}


def ks_advance(rows: int = 4, every: int = 2, scheme: str = "ifrk4") -> dict:
    s = STATE["ks"]
    ks, h = s["ks"], s["h"]
    out_u, out_d, seps = [], [], []
    t0 = time.perf_counter()
    for _ in range(rows):
        if scheme == "etdrk4":
            s["v"] = ks.etdrk4(s["v"], h, every, s["coef"])
        else:
            s["v"] = ks.ifrk4(s["v"], h, every)
        s["t"] += every * h
        u = F.ifft(s["v"]).real
        diff = u[1] - u[0]
        sep = float(np.sqrt(np.mean(diff**2)))
        out_u.append(u[0].round(4).tolist())
        out_d.append(diff.round(6).tolist())
        # log₁₀ of the total growth since the start: earlier re-seeds plus the current separation.
        seps.append([s["t"], (s["log"] + np.log(sep / s["eps"])) / np.log(10)])
        # Once the twins are about as far apart as two random states, restart the twin close by, and keep
        # the accumulated log so the separation chart keeps growing at the Lyapunov rate.
        if sep > 0.2:
            s["log"] += np.log(sep / s["eps"])
            s["v"][1] = s["v"][0] + F.fft(diff * (s["eps"] / sep))
    return {"u": out_u, "d": out_d, "sep": seps, "t": s["t"], "log": s["log"], "eps": s["eps"],
            "ms": (time.perf_counter() - t0) * 1000}


def ks_nudge(x: float, amp: float = 1.5, width: float = 2.0) -> dict:
    s = STATE["ks"]
    ks = s["ks"]
    dx = (ks.x - x + ks.length / 2) % ks.length - ks.length / 2
    bump = amp * np.exp(-(dx**2) / (2 * width**2))
    bump -= bump.mean()
    s["v"] = s["v"] + F.fft(bump)[None, :]
    return {"ok": True}


# --------------------------------------------------------------------------- the FFT itself


def bench(max_pow: int = 13) -> dict:
    rng = np.random.default_rng(0)
    out = {"naive DFT": [], "recursive": [], "iterative": []}
    fns = {"naive DFT": F.dft, "recursive": F.fft_recursive, "iterative": F.fft}
    caps = {"naive DFT": min(max_pow, 11), "recursive": max_pow, "iterative": max_pow + 3}
    for name, fn in fns.items():
        for p in range(3, caps[name] + 1):
            n = 2**p
            x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
            reps, best = 0, float("inf")
            t_end = time.perf_counter() + 0.08
            while reps < 2 or time.perf_counter() < t_end:
                t = time.perf_counter()
                fn(x)
                best = min(best, time.perf_counter() - t)
                reps += 1
            out[name].append([n, best])
    return out


def transform(n: int = 16, kind: str = "pulse") -> dict:
    """A small signal and its FFT, for the butterfly picture."""
    j = np.arange(n)
    x = {"pulse": (j < n // 4).astype(float), "cosine": np.cos(2 * np.pi * 3 * j / n),
         "chirp": np.cos(np.pi * j * j / n), "random": np.random.default_rng(n).standard_normal(n)}[kind]
    X = F.fft(x)
    order = F.bit_reversal(n)
    # Every stage of the iterative algorithm, to animate the butterflies.
    stages = [x[order].astype(complex)]
    a = stages[0].copy()
    m = 1
    while m < n:
        a = a.reshape(n // (2 * m), 2, m)
        w = np.exp(-2j * np.pi * np.arange(m) / (2 * m))
        t = a[:, 1, :] * w
        a = np.stack([a[:, 0, :] + t, a[:, 0, :] - t], axis=1).reshape(n)
        stages.append(a.copy())
        m *= 2
    return {"x": x.tolist(), "re": X.real.tolist(), "im": X.imag.tolist(), "order": order.tolist(),
            "stages": [[s.real.tolist(), s.imag.tolist()] for s in stages],
            "check": float(np.abs(X - F.dft(x)).max())}


# --------------------------------------------------------------------------- differentiation


def derivative(fn: str = "exp(sin x)", n: int = 16, keep_nyquist: bool = False, fd: int = 4) -> dict:
    f, df = D.TEST_FUNCTIONS[fn]
    x = 2 * np.pi * np.arange(n) / n
    fx = f(x)
    ik = 1j * D.wavenumbers(n)
    if n % 2 == 0 and not keep_nyquist:
        ik[n // 2] = 0
    spec_c = F.ifft(ik * F.fft(fx))
    spec = spec_c.real
    fdv = D.finite_difference(fx, fd)
    exact = df(x)
    fine = np.linspace(0, 2 * np.pi, 400)
    coef = np.abs(F.fft(fx))[: n // 2 + 1] / n
    return {"x": x.tolist(), "f": fx.tolist(), "spectral": spec.tolist(), "fd": fdv.tolist(),
            "fine_x": fine.tolist(), "fine_df": df(fine).tolist(), "fine_f": f(fine).tolist(),
            "err_spectral": float(np.abs(spec - exact).max()), "err_fd": float(np.abs(fdv - exact).max()),
            "imag": float(np.abs(spec_c.imag).max()), "coef": coef.tolist()}


def aliasing(k1: int = 5, k2: int = 7, n: int = 32, pad: bool = False) -> dict:
    """The product of cos(k₁x) and cos(k₂x) on an n-point grid, with or without 3/2 zero padding."""
    x = 2 * np.pi * np.arange(n) / n
    a, b = np.cos(k1 * x), np.cos(k2 * x)
    if pad:
        m = 3 * n // 2
        A_, B_ = np.zeros(m, complex), np.zeros(m, complex)
        for src, dst in ((F.fft(a), A_), (F.fft(b), B_)):
            dst[: n // 2] = src[: n // 2]
            dst[-(n // 2):] = src[-(n // 2):]
        prod = F.ifft(A_ * m / n).real * F.ifft(B_ * m / n).real
        P = F.fft(prod) * n / m
        spec = np.zeros(n, complex)
        spec[: n // 2] = P[: n // 2]
        spec[-(n // 2):] = P[-(n // 2):]
    else:
        spec = F.fft(a * b)
    amp = np.abs(spec[: n // 2 + 1]) / n * 2
    amp[0] /= 2
    true = {k1 + k2: 0.5, abs(k1 - k2): 0.5 if k1 != k2 else 1.0}
    return {"amp": amp.tolist(), "true": [[int(k), v] for k, v in true.items()], "n": n}


# --------------------------------------------------------------------------- Navier–Stokes


def ns_start(preset: str = "merger", n: int = 64, nu: float = 5e-4, dealias: bool = True, seed: int = 1) -> dict:
    s = NS2D(n, nu=nu, dealias=dealias)
    if preset == "taylor-green":
        w = s.taylor_green()
    elif preset == "turbulence":
        w = s.random_field(k_peak=n / 16, energy=0.5, seed=seed)
    else:
        w = s.vortex_merger()
    STATE["ns"] = {"s": s, "w": w, "w0": w.copy(), "t": 0.0, "preset": preset,
                   "E0": s.energy(w), "Z0": s.enstrophy(w)}
    return _ns_frame(0.0)


def _ns_frame(ms: float) -> dict:
    st = STATE["ns"]
    s, w = st["s"], st["w"]
    field = F.ifft2(w).real
    energy = s.energy(w) / st["E0"]
    # An aliased run can reach energies of 10¹⁷ before anything overflows; call it blown up long before.
    if not np.isfinite(field).all() or energy > 1e3:
        return {"blown": True, "t": st["t"], "energy": energy if np.isfinite(energy) else None}
    vmax = float(np.percentile(np.abs(field), 99.5)) or 1.0
    k, E = s.spectrum(w)
    out = {"n": s.n, "field": _b64(field, -vmax, vmax), "vmax": vmax, "t": st["t"], "k": k.tolist(),
           "E": E.tolist(), "energy": energy, "enstrophy": s.enstrophy(w) / st["Z0"],
           "ms": ms, "blown": False}
    if st["preset"] == "taylor-green":
        exact = st["w0"] * np.exp(-2 * s.nu * st["t"])
        out["tg_error"] = float(np.abs(w - exact).max() / np.abs(st["w0"]).max())
    return out


def ns_advance(span: float = 0.25, max_steps: int = 40) -> dict:
    st = STATE["ns"]
    s = st["s"]
    t0 = time.perf_counter()
    target = st["t"] + span
    steps = 0
    while st["t"] < target - 1e-12 and steps < max_steps:
        h = min(s.cfl_step(st["w"], 1.0), target - st["t"], 0.1)
        st["w"] = s.step(st["w"], h)
        st["t"] += h
        steps += 1
        if not np.isfinite(st["w"]).all() or s.energy(st["w"]) > 1e3 * st["E0"]:
            break
    return _ns_frame((time.perf_counter() - t0) * 1000)


# --------------------------------------------------------------------------- audio

_BINS: dict = {}


def audio_frame(samples: list, rate: float, rows: int = 192, fmin: float = 55.0, fmax: float = 5000.0) -> dict:
    """One spectrogram column (log-spaced frequency, dB) and the pitch, for a frame of microphone samples."""
    x = np.asarray(samples, float)
    n = len(x)
    key = (n, rate, rows)
    if key not in _BINS:
        edges = np.geomspace(fmin, fmax, rows + 1)
        _BINS[key] = (np.clip(np.round(edges * n / rate).astype(int), 1, n // 2), A.hann(n), np.sum(A.hann(n)) ** 2 / 4)
    edges, win, norm = _BINS[key]
    P = np.abs(F.rfft((x - x.mean()) * win)) ** 2 / norm
    # Each display row takes the strongest bin in its band (bands below one bin wide reuse the nearest bin).
    col = np.array([P[a: max(b, a + 1)].max() for a, b in zip(edges[:-1], edges[1:])])
    db = 10 * np.log10(np.maximum(col, 1e-12))
    level = float(10 * np.log10(np.mean(x * x) + 1e-12))
    f0, ap = (None, 1.0) if level < -55 else A.yin(x, rate, fmin=60, fmax=1500)
    out = {"db": np.round(db, 1).tolist(), "level": level, "f0": f0, "aperiodic": ap}
    if f0:
        name, cents, midi = A.note(f0)
        out.update(note=name, cents=cents, midi=midi)
    return out


def melody(rate: float = 44100.0) -> dict:
    """A short test tune for the page to play when there is no microphone."""
    notes = [261.63, 293.66, 329.63, 349.23, 392.0, 392.0, 440.0, 392.0, 349.23, 329.63, 293.66, 261.63]
    return {"notes": notes, "durations": [0.32] * len(notes)}


ENDPOINTS = {"warm": warm, "ks_start": ks_start, "ks_advance": ks_advance, "ks_nudge": ks_nudge, "bench": bench,
             "transform": transform, "derivative": derivative, "aliasing": aliasing, "ns_start": ns_start,
             "ns_advance": ns_advance, "audio_frame": audio_frame, "melody": melody}


def dispatch(fn: str, args_json: str) -> str:
    return json.dumps(ENDPOINTS[fn](**json.loads(args_json)))

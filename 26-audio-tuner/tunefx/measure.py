"""Measuring a frequency response, to check a filter does what its transfer function says.

Noise (H1 estimator). Drive the system with white noise x and record y. Averaging over many windowed segments,
    H(f) ≈ S_xy(f) / S_xx(f),   S_xy = E[conj(X)·Y],  S_xx = E[|X|²]   (Welch's method)
Noise added at the output is uncorrelated with x and averages out of S_xy. The coherence
|S_xy|² / (S_xx S_yy) says how much of y is explained linearly by x (1 = all of it).

Exponential sweep (Farina, 2000). Play a sweep whose frequency rises exponentially; convolving the output with
the time-reversed sweep, attenuated by 6 dB/octave, compresses it back into an impulse response. Distortion
products land at negative times and can be windowed away, which makes this the standard way to measure rooms
and loudspeakers. Dividing by the same procedure applied to a straight wire cancels the sweep's own band limits.
"""

from __future__ import annotations

import numpy as np

from . import tones


def welch_h1(x, y, rate: float, nperseg: int = 4096):
    """Frequency response and coherence from input x and output y. Returns (freqs, H, coherence)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)[: len(x)]
    hop = nperseg // 2
    w = np.hanning(nperseg)
    starts = np.arange(0, len(x) - nperseg + 1, hop)
    if len(starts) == 0:
        raise ValueError("signal shorter than one segment")
    idx = starts[:, None] + np.arange(nperseg)[None, :]
    X = np.fft.rfft(x[idx] * w, axis=1)
    Y = np.fft.rfft(y[idx] * w, axis=1)
    sxx = np.mean(np.abs(X) ** 2, axis=0)
    syy = np.mean(np.abs(Y) ** 2, axis=0)
    sxy = np.mean(np.conj(X) * Y, axis=0)
    H = sxy / np.maximum(sxx, 1e-300)
    coh = np.abs(sxy) ** 2 / np.maximum(sxx * syy, 1e-300)
    return np.fft.rfftfreq(nperseg, 1 / rate), H, coh


def sweep_ir(system, rate: float, f1: float = 20.0, f2: float = 20000.0, seconds: float = 3.0, tail: float = 0.5):
    """Impulse response of `system` (a function from signal to signal) by the exponential-sweep method."""
    f2 = min(f2, 0.48 * rate)
    s = tones.exp_sweep(f1, f2, seconds, rate, amp=0.5)
    x = np.concatenate((s, np.zeros(int(tail * rate))))
    t = np.arange(len(s)) / rate
    k = np.log(f2 / f1)
    # Reversed sweep, attenuated 6 dB/octave: the sweep spends equal time per octave, so its energy per Hz falls
    # as 1/f; the envelope flattens that so the deconvolved response is flat.
    inv = s[::-1] * np.exp(-t * k / seconds)
    n = len(x) + len(inv) - 1
    size = 1 << int(np.ceil(np.log2(n)))
    INV = np.fft.rfft(inv, size)
    y = np.asarray(system(x), float)[: len(x)]
    ir = np.fft.irfft(np.fft.rfft(y, size) * INV, size)
    ref = np.fft.irfft(np.fft.rfft(x, size) * INV, size)
    # The linear response is centred on len(s) − 1, with band-limited ringing on both sides; the n-th harmonic's
    # distortion arrives seconds·ln(n)/ln(f2/f1) earlier (0.3 s for the 2nd, here). Keep 50 ms before the centre.
    start = len(s) - 1 - int(0.05 * rate)
    end = start + int((tail + 0.05) * rate)
    return ir[start:end], ref[start:end]


def sweep_response(system, rate: float, freqs, **kw):
    """Measured H(f) at the requested frequencies: IR spectrum over the wire's IR spectrum."""
    ir, ref = sweep_ir(system, rate, **kw)
    size = 1 << int(np.ceil(np.log2(len(ir) * 2)))
    f_grid = np.fft.rfftfreq(size, 1 / rate)
    H = np.fft.rfft(ir, size) / np.fft.rfft(ref, size)
    return np.interp(freqs, f_grid, H.real) + 1j * np.interp(freqs, f_grid, H.imag)


def noise_response(system, rate: float, freqs, seconds: float = 4.0, nperseg: int = 8192, seed: int = 0):
    x = tones.noise(seconds, rate, amp=0.25, seed=seed)
    y = np.asarray(system(x), float)
    f, H, coh = welch_h1(x, y, rate, nperseg)
    out = np.interp(freqs, f, H.real) + 1j * np.interp(freqs, f, H.imag)
    return out, np.interp(freqs, f, coh)


def log_freqs(lo: float = 20.0, hi: float = 20000.0, n: int = 200) -> np.ndarray:
    return np.geomspace(lo, hi, n)

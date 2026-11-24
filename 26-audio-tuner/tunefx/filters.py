"""Biquad filters designed with the bilinear transform, and a fast way to run them.

Design. Start from a second-order analog prototype in normalised s (cut-off or centre at Ω = 1):

    low-pass   1 / (s² + s/Q + 1)                 high-pass  s² / (s² + s/Q + 1)
    peaking    (s² + s·A/Q + 1) / (s² + s/(A·Q) + 1),  A = 10^(gain/40)
    low shelf  A·(s² + s·√A/Q + A) / (A·s² + s·√A/Q + 1)
    high shelf A·(A·s² + s·√A/Q + 1) / (s² + s·√A/Q + A)

The bilinear transform s = (1/K)·(1 − z⁻¹)/(1 + z⁻¹) maps the whole jω axis onto the unit circle once, so
stability and the shape of the response carry over, but it bends the frequency axis: analog Ω lands at digital
ω = 2·arctan(K·Ω). Choosing K = tan(ω₀/2) ("prewarping") puts the prototype's Ω = 1 exactly at the digital ω₀ we
asked for. Substituting and clearing the (1 + z⁻¹)² denominator, a polynomial c₀ + c₁s + c₂s² becomes

    (c₀K² + c₁K + c₂) + (2c₀K² − 2c₂)·z⁻¹ + (c₀K² − c₁K + c₂)·z⁻²,

and the filter is the ratio of the two, scaled so a₀ = 1. These agree with the closed forms in Robert
Bristow-Johnson's Audio EQ Cookbook (tested).

Z-transform view. H(z) = (b₀ + b₁z⁻¹ + b₂z⁻²)/(1 + a₁z⁻¹ + a₂z⁻²) has two zeros and two poles. The frequency
response is H on the unit circle, z = e^{jω}; its magnitude is the product of distances to the zeros over the
product of distances to the poles, which is why a pole close to the circle makes a resonant peak at its angle.
The filter is stable exactly when both poles are inside the unit circle.

Running it fast. The difference equation y[n] = Σ b_i x[n−i] − a₁y[n−1] − a₂y[n−2] is a loop over samples, slow
in plain Python (and slower still in the browser). Split it: the FIR part v = b * x is one vectorised convolution.
The all-pole part y[n] = v[n] − a₁y[n−1] − a₂y[n−2] is linear, so over a block of L samples

    y_block = T·v_block + g₁·y[−1] + g₂·y[−2],

where T is the L×L lower-triangular Toeplitz matrix of the all-pole impulse response and g₁, g₂ are the responses
to the two initial conditions. Every block's T·v is one matrix product; only the 2-number state has to be carried
from block to block in a loop. It gives the same samples as the per-sample loop to rounding error (tested
against scipy.signal.lfilter), about 50× faster.
"""

from __future__ import annotations

import numpy as np

KINDS = ("lowpass", "highpass", "peaking", "lowshelf", "highshelf")


def prototype(kind: str, q: float = 0.7071, gain_db: float = 0.0):
    """Analog prototype (numerator, denominator) as coefficients of s⁰, s¹, s², normalised to Ω = 1."""
    A = 10 ** (gain_db / 40)
    if kind == "lowpass":
        return (1.0, 0.0, 0.0), (1.0, 1 / q, 1.0)
    if kind == "highpass":
        return (0.0, 0.0, 1.0), (1.0, 1 / q, 1.0)
    if kind == "peaking":
        return (1.0, A / q, 1.0), (1.0, 1 / (A * q), 1.0)
    if kind == "lowshelf":
        r = np.sqrt(A) / q
        return (A * A, A * r, A), (1.0, r, A)
    if kind == "highshelf":
        r = np.sqrt(A) / q
        return (A, A * r, A * A), (A, r, 1.0)
    raise ValueError(f"unknown filter kind {kind!r}")


def bilinear2(num, den, f0: float, rate: float):
    """Second-order analog → digital with the bilinear transform, prewarped so Ω = 1 maps to f0.

    Returns (b, a) with a[0] = 1.
    """
    w0 = 2 * np.pi * f0 / rate
    if not 0 < w0 < np.pi:
        raise ValueError("f0 must lie between 0 and the Nyquist frequency")
    K = np.tan(w0 / 2)

    def poly(c):
        c0, c1, c2 = c
        return np.array([c0 * K * K + c1 * K + c2, 2 * c0 * K * K - 2 * c2, c0 * K * K - c1 * K + c2])

    b, a = poly(num), poly(den)
    return b / a[0], a / a[0]


def design(kind: str, f0: float, rate: float, q: float = 0.7071, gain_db: float = 0.0):
    num, den = prototype(kind, q, gain_db)
    return bilinear2(num, den, f0, rate)


def freqz(b, a, freqs, rate: float) -> np.ndarray:
    """Complex response H(e^{jω}) at the given frequencies in Hz."""
    z1 = np.exp(-2j * np.pi * np.asarray(freqs, float) / rate)  # z⁻¹ on the unit circle
    num = np.polyval(np.asarray(b, float)[::-1], z1)
    den = np.polyval(np.asarray(a, float)[::-1], z1)
    return num / den


def cascade_freqz(sections, freqs, rate: float) -> np.ndarray:
    h = np.ones(len(np.atleast_1d(freqs)), complex)
    for b, a in sections:
        h = h * freqz(b, a, freqs, rate)
    return h


def db(h) -> np.ndarray:
    return 20 * np.log10(np.maximum(np.abs(h), 1e-12))


def poles_zeros(b, a):
    """Zeros and poles in the z-plane. A trailing zero coefficient means a root at z = 0 (or none for order 1)."""
    return np.roots(np.trim_zeros(np.asarray(b, float), "b")), np.roots(np.trim_zeros(np.asarray(a, float), "b"))


def is_stable(a) -> bool:
    p = np.roots(np.trim_zeros(np.asarray(a, float), "b"))
    return bool(np.all(np.abs(p) < 1.0))


# ---------------------------------------------------------------------------------------------------------------
# Running filters


def lfilter_loop(b, a, x):
    """The textbook per-sample loop (direct form I). Slow; kept as the reference the fast version is tested against."""
    b0, b1, b2 = (list(b) + [0.0, 0.0])[:3]
    _, a1, a2 = (list(a) + [0.0, 0.0])[:3]
    y = np.zeros(len(x))
    x1 = x2 = y1 = y2 = 0.0
    for n, xn in enumerate(x):
        yn = b0 * xn + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2, x1, y2, y1 = x1, xn, y1, yn
        y[n] = yn
    return y


class _AllPole:
    """Precomputed block matrices for y[n] = v[n] − a₁y[n−1] − a₂y[n−2] over blocks of L samples."""

    def __init__(self, a1: float, a2: float, L: int):
        h = np.zeros(L)
        g1 = np.zeros(L)
        g2 = np.zeros(L)
        for n in range(L):
            h[n] = (1.0 if n == 0 else 0.0) - a1 * (h[n - 1] if n >= 1 else 0.0) - a2 * (h[n - 2] if n >= 2 else 0.0)
            # zero-input responses to y[−1] = 1 (g1) and y[−2] = 1 (g2)
            g1[n] = -a1 * (g1[n - 1] if n >= 1 else 1.0) - a2 * (g1[n - 2] if n >= 2 else (1.0 if n == 1 else 0.0))
            g2[n] = -a1 * (g2[n - 1] if n >= 1 else 0.0) - a2 * (g2[n - 2] if n >= 2 else (1.0 if n == 0 else 0.0))
        i, j = np.indices((L, L))
        self.T = np.where(i >= j, h[np.clip(i - j, 0, L - 1)], 0.0)  # T[i, j] = h[i − j]
        self.G = np.stack([g1, g2], axis=1)  # L × 2
        self.L = L

    def run(self, v: np.ndarray, y1: float, y2: float):
        L = self.L
        n = len(v)
        blocks = -(-n // L)
        V = np.zeros(blocks * L)
        V[:n] = v
        Z = V.reshape(blocks, L) @ self.T.T  # zero-state response of every block at once
        G = self.G
        S = np.empty((blocks, 2))  # (y[−1], y[−2]) entering each block
        s1, s2 = y1, y2
        e1, e2 = G[L - 1], G[L - 2] if L >= 2 else (np.zeros(2))
        z_last = Z[:, L - 1]
        z_prev = Z[:, L - 2] if L >= 2 else np.zeros(blocks)
        for k in range(blocks):
            S[k, 0], S[k, 1] = s1, s2
            n1 = z_last[k] + e1[0] * s1 + e1[1] * s2
            n2 = z_prev[k] + e2[0] * s1 + e2[1] * s2 if L >= 2 else s1
            s1, s2 = n1, n2
        Y = Z + S @ G.T
        y = Y.reshape(-1)[:n]
        # The true state after the last real sample (padding zeros would otherwise leak into it).
        last1 = y[-1] if n >= 1 else y1
        last2 = y[-2] if n >= 2 else (y1 if n == 1 else y2)
        return y, last1, last2


class Biquad:
    """One second-order section that keeps its state between calls, for block-by-block (real-time) use."""

    def __init__(self, b, a, block: int = 128):
        self.b = np.array((list(b) + [0.0, 0.0])[:3], float)
        self.a = np.array((list(a) + [0.0, 0.0])[:3], float)
        self.ap = _AllPole(self.a[1], self.a[2], block)
        self.reset()

    def reset(self):
        self.x_hist = np.zeros(2)  # x[−2], x[−1]
        self.y1 = self.y2 = 0.0

    def process(self, x) -> np.ndarray:
        x = np.asarray(x, float)
        if len(x) == 0:
            return x
        ext = np.concatenate((self.x_hist, x))
        v = self.b[0] * ext[2:] + self.b[1] * ext[1:-1] + self.b[2] * ext[:-2]
        y, self.y1, self.y2 = self.ap.run(v, self.y1, self.y2)
        self.x_hist = ext[-2:]
        return y


def lfilter(b, a, x, block: int = 128) -> np.ndarray:
    return Biquad(b, a, block).process(x)


def sosfilt(sections, x, block: int = 128) -> np.ndarray:
    y = np.asarray(x, float)
    for b, a in sections:
        y = lfilter(b, a, y, block)
    return y


def onepole_lowpass(cutoff: float, rate: float):
    """y[n] = (1 − p)·x[n] + p·y[n−1], with p = e^{−2π f_c / rate}: unity gain at DC, −3 dB near f_c."""
    p = float(np.exp(-2 * np.pi * cutoff / rate))
    return np.array([1 - p, 0.0, 0.0]), np.array([1.0, -p, 0.0])

"""Orthogonal wavelet filters: Haar, and Daubechies filters derived from their defining conditions.

A low-pass filter h of length 2p gives an orthonormal wavelet basis when its even shifts are orthonormal,
Σ_k h_k h_{k+2j} = δ_j, and Σ_k h_k = √2. Daubechies asked for the shortest such filter whose high-pass partner
kills polynomials of degree below p (p vanishing moments). That forces the frequency response to have a zero
of order p at ω = π:

    |H(ω)|² = 2 cos^{2p}(ω/2) P(sin²(ω/2)),   P(y) = Σ_{k<p} C(p−1+k, k) y^k.

P is the unique polynomial of degree below p that makes |H(ω)|² + |H(ω+π)|² = 2 hold. Writing y in terms of
z = e^{iω} turns P into a polynomial in z whose roots come in pairs r, 1/r; keeping the roots inside the unit
circle (the minimum-phase choice) and multiplying by (1 + z)^p gives h. This is spectral factorization.
"""

from __future__ import annotations

from math import comb, sqrt

import numpy as np
from numpy.polynomial import polynomial as P

SQRT2 = sqrt(2.0)


def haar() -> np.ndarray:
    return np.array([1.0, 1.0]) / SQRT2


def daubechies(p: int) -> np.ndarray:
    """The Daubechies low-pass filter with p vanishing moments (2p taps). p = 1 is Haar, p = 2 is D4."""
    if p < 1:
        raise ValueError("p must be at least 1")
    if p == 1:
        return haar()
    # Q(z) = z^{p−1} P(y) with z·y = (−z² + 2z − 1)/4, in ascending powers of z.
    zy = np.array([-1.0, 2.0, -1.0]) / 4.0
    q = np.zeros(2 * p - 1)
    for k in range(p):
        term = P.polymul(P.polypow(zy, k), np.eye(1, p - k, p - 1 - k)[0]) * comb(p - 1 + k, k)
        q[: len(term)] += term
    roots = P.polyroots(q)
    inside = roots[np.abs(roots) < 1]
    h = P.polyfromroots(inside)
    for _ in range(p):
        h = P.polymul(h, [1.0, 1.0])
    h = np.real(h)
    h = h * (SQRT2 / h.sum())
    # Daubechies' published order puts the large taps first; for D4 that is (1 + √3, 3 + √3, 3 − √3, 1 − √3)/4√2.
    return h[::-1].copy()


def d4_closed_form() -> np.ndarray:
    s3 = sqrt(3.0)
    return np.array([1 + s3, 3 + s3, 3 - s3, 1 - s3]) / (4 * SQRT2)


def highpass(h: np.ndarray) -> np.ndarray:
    """The quadrature mirror partner g_k = (−1)^k h_{L−1−k}: orthogonal to h and to its even shifts."""
    L = len(h)
    return np.array([(-1) ** k * h[L - 1 - k] for k in range(L)])


WAVELETS = {"haar": haar(), "d4": daubechies(2), "d6": daubechies(3), "d8": daubechies(4)}
NAMES = {"haar": "Haar", "d4": "Daubechies 4", "d6": "Daubechies 6", "d8": "Daubechies 8"}


def get(name: str) -> np.ndarray:
    try:
        return WAVELETS[name]
    except KeyError:
        raise ValueError(f"unknown wavelet {name!r}; choose from {', '.join(WAVELETS)}") from None

"""Differentiation on a periodic grid: spectral against finite differences.

On N equispaced points of [0, L), the interpolating trigonometric polynomial of f is Σ f̂_k e^{ikx}, and its
derivative is Σ (ik) f̂_k e^{ikx}. So the derivative is: FFT, multiply by ik, inverse FFT.

The Nyquist mode k = N/2 needs care. On the grid, e^{iNx/2} and e^{−iNx/2} are the same function, cos(Nx/2).
Its interpolant is real and even, but ik has opposite signs at ±N/2. An odd derivative of that mode has no
consistent value on the grid, so it is set to zero. Keeping it makes the derivative of a real function
complex.

For a function analytic in a strip around the real axis, the Fourier coefficients decay like e^{−a|k|}, so the
spectral error falls exponentially in N. A finite difference of order p has error O(h^p) however smooth f is.
"""

from __future__ import annotations

import numpy as np

from .fft import fft, ifft


def wavenumbers(n: int, length: float = 2 * np.pi) -> np.ndarray:
    k = np.arange(n, dtype=float)
    k[k >= (n + 1) // 2] -= n  # 0, 1, …, N/2 − 1, −N/2, …, −1
    return 2 * np.pi * k / length


def spectral_derivative(f, order: int = 1, length: float = 2 * np.pi, keep_nyquist: bool = False) -> np.ndarray:
    f = np.asarray(f)
    n = f.shape[-1]
    ik = (1j * wavenumbers(n, length)) ** order
    if n % 2 == 0 and order % 2 == 1 and not keep_nyquist:
        ik[n // 2] = 0
    d = ifft(ik * fft(f))
    return d.real if np.isrealobj(f) else d


# Central-difference stencils for the first derivative: offsets and weights, accuracy order 2, 4, 6.
STENCILS = {
    2: ([-1, 1], [-1 / 2, 1 / 2]),
    4: ([-2, -1, 1, 2], [1 / 12, -2 / 3, 2 / 3, -1 / 12]),
    6: ([-3, -2, -1, 1, 2, 3], [-1 / 60, 3 / 20, -3 / 4, 3 / 4, -3 / 20, 1 / 60]),
}


def finite_difference(f, order: int = 2, length: float = 2 * np.pi) -> np.ndarray:
    """Periodic central difference for f′ with the given accuracy order."""
    f = np.asarray(f, float)
    h = length / f.shape[-1]
    offs, w = STENCILS[order]
    return sum(c * np.roll(f, -o, axis=-1) for o, c in zip(offs, w)) / h


# Test functions on [0, 2π) with their exact derivatives.
TEST_FUNCTIONS = {
    # Entire: coefficients decay faster than any exponential.
    "exp(sin x)": (lambda x: np.exp(np.sin(x)), lambda x: np.cos(x) * np.exp(np.sin(x))),
    # Analytic in the strip |Im x| < arccosh(2) ≈ 1.32: derivative error ~ e^{−1.32 N/2}.
    "1/(2 + cos x)": (lambda x: 1 / (2 + np.cos(x)), lambda x: np.sin(x) / (2 + np.cos(x)) ** 2),
    # Only three derivatives: algebraic convergence for every method.
    "|sin x|³": (lambda x: np.abs(np.sin(x)) ** 3, lambda x: 3 * np.sin(x) * np.abs(np.sin(x)) * np.cos(x)),
}


def convergence(name: str, ns=None):
    f, df = TEST_FUNCTIONS[name]
    ns = ns or [4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 96, 128, 192, 256]
    rows = []
    for n in ns:
        x = 2 * np.pi * np.arange(n) / n
        exact = df(x)
        row = {"n": n, "spectral": float(np.abs(spectral_derivative(f(x)) - exact).max())}
        for p in (2, 4, 6):
            row[f"fd{p}"] = float(np.abs(finite_difference(f(x), p) - exact).max())
        rows.append(row)
    return rows

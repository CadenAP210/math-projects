"""The discrete Fourier transform, three ways.

    X_k = Σ_{n=0}^{N-1} x_n e^{−2πi kn/N}

The naive DFT is a matrix–vector product: O(N²). Cooley–Tukey splits x into even and odd samples,

    X_k = E_k + w^k O_k,   X_{k+N/2} = E_k − w^k O_k,   w = e^{−2πi/N},

where E and O are the half-length DFTs of the even and odd samples. Each level costs O(N), and there are
log₂ N levels, which gives O(N log N).

The recursive version follows that formula directly. The iterative version first permutes the input into
bit-reversed order, so that the recursion's leaves sit next to each other. It then runs log₂ N passes of
butterflies in place. Each pass is a handful of NumPy operations over every butterfly (and every row of a
batch) at once, which is what makes it fast enough to run live in a browser.

Every function transforms along the last axis, so a batch of signals or the rows of an image go in one call.
Lengths that are not powers of two use Bluestein's algorithm, which rewrites the DFT as a convolution and
does that convolution with power-of-two FFTs.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np


def dft_matrix(n: int, unitary: bool = False) -> np.ndarray:
    k = np.arange(n)
    F = np.exp(-2j * np.pi * np.outer(k, k) / n)
    return F / np.sqrt(n) if unitary else F


def dft(x) -> np.ndarray:
    """O(N²): multiply by the DFT matrix."""
    x = np.asarray(x, complex)
    return x @ dft_matrix(x.shape[-1]).T


def fft_recursive(x) -> np.ndarray:
    """Radix-2 Cooley–Tukey, straight from the even/odd split. N must be a power of two."""
    x = np.asarray(x, complex)
    n = x.shape[-1]
    if n == 1:
        return x.copy()
    if n & (n - 1):
        raise ValueError("length must be a power of two")
    E = fft_recursive(x[..., 0::2])
    O = fft_recursive(x[..., 1::2])
    w = np.exp(-2j * np.pi * np.arange(n // 2) / n) * O
    return np.concatenate([E + w, E - w], axis=-1)


@lru_cache(maxsize=64)
def bit_reversal(n: int) -> np.ndarray:
    """The permutation that sends index i to the index whose log₂ n binary digits are i's, reversed."""
    bits = n.bit_length() - 1
    i = np.arange(n)
    r = np.zeros(n, dtype=np.int64)
    for b in range(bits):
        r |= ((i >> b) & 1) << (bits - 1 - b)
    return r


@lru_cache(maxsize=64)
def _twiddles(n: int) -> np.ndarray:
    return np.exp(-2j * np.pi * np.arange(n // 2) / n)


def _fft_pow2(x: np.ndarray, inverse: bool) -> np.ndarray:
    n = x.shape[-1]
    lead = x.shape[:-1]
    a = x[..., bit_reversal(n)].reshape(-1, n).astype(complex)
    W = _twiddles(n)
    if inverse:
        W = W.conj()
    m = 1  # half-size of the blocks being merged
    while m < n:
        # Blocks of length 2m: first halves are the "even" DFTs, second halves the "odd" ones.
        a = a.reshape(a.shape[0], n // (2 * m), 2, m)
        w = W[:: n // (2 * m)][:m]  # e^{∓2πi j / 2m}, j < m
        t = a[:, :, 1, :] * w
        u = a[:, :, 0, :]
        a = np.stack([u + t, u - t], axis=2)
        m *= 2
    return a.reshape(*lead, n)


def _bluestein(x: np.ndarray, inverse: bool) -> np.ndarray:
    """Any length n, using kn = (k² + n² − (k − n)²) / 2 to turn the DFT into a convolution with a chirp."""
    n = x.shape[-1]
    sign = 1 if inverse else -1
    k = np.arange(n)
    chirp = np.exp(sign * 1j * np.pi * (k * k % (2 * n)) / n)
    m = 1 << (2 * n - 1).bit_length()
    a = np.zeros(x.shape[:-1] + (m,), complex)
    a[..., :n] = x * chirp
    b = np.zeros(m, complex)
    b[:n] = chirp.conj()
    b[m - n + 1:] = chirp[1:][::-1].conj()
    conv = _fft_pow2(_fft_pow2(a, False) * _fft_pow2(b, False), True) / m
    return conv[..., :n] * chirp


def fft(x) -> np.ndarray:
    """Forward DFT along the last axis: iterative radix-2 for powers of two, Bluestein otherwise."""
    x = np.asarray(x, complex)
    n = x.shape[-1]
    if n <= 1:
        return x.copy()
    return _fft_pow2(x, False) if n & (n - 1) == 0 else _bluestein(x, False)


def ifft(X) -> np.ndarray:
    X = np.asarray(X, complex)
    n = X.shape[-1]
    if n <= 1:
        return X.copy()
    y = _fft_pow2(X, True) if n & (n - 1) == 0 else _bluestein(X, True)
    return y / n


def fft2(a) -> np.ndarray:
    """2-D DFT: transform the rows, then the columns."""
    return np.swapaxes(fft(np.swapaxes(fft(a), -1, -2)), -1, -2)


def ifft2(A) -> np.ndarray:
    return np.swapaxes(ifft(np.swapaxes(ifft(A), -1, -2)), -1, -2)


def rfft(x) -> np.ndarray:
    """The non-negative frequencies of a real signal's DFT (bins 0 … N/2)."""
    x = np.asarray(x, float)
    return fft(x)[..., : x.shape[-1] // 2 + 1]


def irfft(X, n: int) -> np.ndarray:
    """Inverse of rfft for a real signal of length n, rebuilding the negative frequencies by symmetry."""
    X = np.asarray(X, complex)
    full = np.zeros(X.shape[:-1] + (n,), complex)
    full[..., : X.shape[-1]] = X
    tail = X[..., 1: (n + 1) // 2]
    full[..., n - tail.shape[-1]:] = np.conj(tail[..., ::-1])
    return ifft(full).real


def fftfreq(n: int, d: float = 1.0) -> np.ndarray:
    k = np.arange(n)
    k[k >= (n + 1) // 2] -= n
    return k / (n * d)


def convolve_circular(a, b) -> np.ndarray:
    """Circular convolution by the convolution theorem: DFT(a ⊛ b) = DFT(a) · DFT(b)."""
    return ifft(fft(a) * fft(b))

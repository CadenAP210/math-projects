"""Cholesky factorization for the interior-point normal equations, with a safeguard for the boundary.

Near the optimum the normal matrix M = A D Aᵀ has entries D_jj = x_j / s_j that run from about 10¹⁰ (basic
variables) to 10⁻¹⁰ (non-basic ones), so M becomes nearly singular. Roundoff can then produce a pivot that is
tiny or even negative. Following S. Wright (1999), such a pivot is replaced by 10¹²⁸: the matching component
of the solution becomes zero instead of garbage, which is what the exact solution tends to anyway.

The factorization is blocked so that the bulk of the work is one matrix product per block, which NumPy hands
to BLAS. That keeps it fast in the browser, where a pure-Python loop over entries would be hopeless.
"""

from __future__ import annotations

import numpy as np

BIG = 1e128
BLOCK = 48


def _unblocked(A: np.ndarray, tol: float) -> int:
    """In place: overwrite the lower triangle of A with its Cholesky factor. Returns the number of fixed pivots."""
    n = A.shape[0]
    fixed = 0
    for k in range(n):
        d = A[k, k]
        if not d > tol:
            d = BIG
            fixed += 1
        d = np.sqrt(d)
        A[k, k] = d
        if k + 1 < n:
            A[k + 1 :, k] /= d
            v = A[k + 1 :, k]
            A[k + 1 :, k + 1 :] -= np.outer(v, v)
    return fixed


def cholesky(M: np.ndarray, rel_tol: float = 1e-14) -> tuple[np.ndarray, int]:
    """Lower-triangular L with L Lᵀ ≈ M, and how many pivots were too small and had to be replaced."""
    A = np.array(M, dtype=float, copy=True)
    n = A.shape[0]
    if n == 0:
        return A, 0
    tol = rel_tol * max(float(np.max(np.abs(np.diag(A)))), 1e-300)
    fixed = 0
    for k0 in range(0, n, BLOCK):
        k1 = min(k0 + BLOCK, n)
        fixed += _unblocked(A[k0:k1, k0:k1], tol)
        if k1 < n:
            L11 = np.tril(A[k0:k1, k0:k1])
            # L21 = A21 L11⁻ᵀ, then the trailing block loses L21 L21ᵀ.
            L21 = forward(L11, A[k1:, k0:k1].T).T
            A[k1:, k0:k1] = L21
            A[k1:, k1:] -= L21 @ L21.T
    return np.tril(A), fixed


def forward(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve L x = b for lower-triangular L (b may have several columns)."""
    b = np.array(b, dtype=float, copy=True)
    n = L.shape[0]
    for k0 in range(0, n, BLOCK):
        k1 = min(k0 + BLOCK, n)
        if k0:
            b[k0:k1] -= L[k0:k1, :k0] @ b[:k0]
        for i in range(k0, k1):
            if i > k0:
                b[i] -= L[i, k0:i] @ b[k0:i]
            b[i] /= L[i, i]
    return b


def backward(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve Lᵀ x = b for lower-triangular L."""
    b = np.array(b, dtype=float, copy=True)
    n = L.shape[0]
    U = L.T
    for k1 in range(n, 0, -BLOCK):
        k0 = max(k1 - BLOCK, 0)
        if k1 < n:
            b[k0:k1] -= U[k0:k1, k1:] @ b[k1:]
        for i in range(k1 - 1, k0 - 1, -1):
            if i < k1 - 1:
                b[i] -= U[i, i + 1 : k1] @ b[i + 1 : k1]
            b[i] /= U[i, i]
    return b


def cho_solve(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    return backward(L, forward(L, b))

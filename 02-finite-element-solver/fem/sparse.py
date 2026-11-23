"""A small compressed-sparse-row matrix and the conjugate gradient method.

Only what the solver needs: assembly from (row, col, value) triplets with duplicates summed, products with
a vector, the diagonal, and extraction of the block of free rows and columns. Tests check it against
scipy.sparse; the web page doesn't need scipy at all.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CSR:
    shape: tuple[int, int]
    indptr: np.ndarray
    indices: np.ndarray
    data: np.ndarray
    rows: np.ndarray  # row of each stored entry, kept for fast products

    @classmethod
    def from_triplets(cls, rows, cols, vals, shape) -> "CSR":
        rows, cols = np.asarray(rows, np.int64).ravel(), np.asarray(cols, np.int64).ravel()
        vals = np.asarray(vals, float).ravel()
        key = rows * shape[1] + cols
        uniq, inv = np.unique(key, return_inverse=True)
        data = np.bincount(inv.ravel(), vals, len(uniq))
        r, c = uniq // shape[1], uniq % shape[1]
        indptr = np.concatenate([[0], np.cumsum(np.bincount(r, minlength=shape[0]))])
        return cls(shape, indptr, c, data, r)

    @property
    def nnz(self) -> int:
        return len(self.data)

    def __matmul__(self, x: np.ndarray) -> np.ndarray:
        return np.bincount(self.rows, self.data * x[self.indices], self.shape[0])

    def diagonal(self) -> np.ndarray:
        d = np.zeros(min(self.shape))
        on = self.rows == self.indices
        d[self.rows[on]] = self.data[on]
        return d

    def toarray(self) -> np.ndarray:
        A = np.zeros(self.shape)
        np.add.at(A, (self.rows, self.indices), self.data)
        return A

    def submatrix(self, keep_rows: np.ndarray, keep_cols: np.ndarray) -> "CSR":
        """The block with the given rows and columns (boolean masks), renumbered from zero."""
        rmap = np.cumsum(keep_rows) - 1
        cmap = np.cumsum(keep_cols) - 1
        on = keep_rows[self.rows] & keep_cols[self.indices]
        return CSR.from_triplets(rmap[self.rows[on]], cmap[self.indices[on]], self.data[on],
                                 (int(keep_rows.sum()), int(keep_cols.sum())))

    def is_symmetric(self, tol: float = 1e-12) -> bool:
        T = CSR.from_triplets(self.indices, self.rows, self.data, self.shape[::-1])
        return bool(np.array_equal(T.indices, self.indices) and np.allclose(T.data, self.data, atol=tol * abs(self.data).max()))


@dataclass
class CGResult:
    x: np.ndarray
    iterations: int
    residuals: list[float]
    converged: bool


def cg(A: CSR, b: np.ndarray, x0=None, tol: float = 1e-10, maxiter: int | None = None,
       precondition: bool = True) -> CGResult:
    """Conjugate gradients for symmetric positive definite A, optionally with a Jacobi (diagonal)
    preconditioner. Stops when ‖r‖ ≤ tol · ‖b‖."""
    n = len(b)
    maxiter = maxiter or 10 * n
    x = np.zeros(n) if x0 is None else np.array(x0, float)
    Minv = 1.0 / A.diagonal() if precondition else np.ones(n)
    r = b - A @ x
    z = Minv * r
    p = z.copy()
    rz = r @ z
    bnorm = float(np.linalg.norm(b)) or 1.0
    res = [float(np.linalg.norm(r)) / bnorm]
    for k in range(1, maxiter + 1):
        if res[-1] <= tol:
            return CGResult(x, k - 1, res, True)
        Ap = A @ p
        alpha = rz / (p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        res.append(float(np.linalg.norm(r)) / bnorm)
        z = Minv * r
        rz_new = r @ z
        p = z + (rz_new / rz) * p
        rz = rz_new
    return CGResult(x, maxiter, res, res[-1] <= tol)

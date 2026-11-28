"""A minimal sparse matrix (coordinate form) with the two products everything here needs.

numpy's bincount does the scatter-add, so A @ x and Aᵀ @ y are each one vectorised pass over the non-zeros.
Pyodide ships scipy, but loading it costs several seconds in the browser, and these two products are all
logistic regression and the SVD need.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Coo:
    row: np.ndarray
    col: np.ndarray
    val: np.ndarray
    shape: tuple

    def matvec(self, x: np.ndarray) -> np.ndarray:
        return np.bincount(self.row, self.val * x[self.col], minlength=self.shape[0])

    def rmatvec(self, y: np.ndarray) -> np.ndarray:
        return np.bincount(self.col, self.val * y[self.row], minlength=self.shape[1])

    def rows(self, keep: np.ndarray) -> "Coo":
        """The sub-matrix of the given rows, renumbered 0..len(keep)−1."""
        new = -np.ones(self.shape[0], np.int64)
        new[keep] = np.arange(len(keep))
        m = new[self.row] >= 0
        return Coo(new[self.row[m]], self.col[m], self.val[m], (len(keep), self.shape[1]))

    def dense(self) -> np.ndarray:
        out = np.zeros(self.shape)
        np.add.at(out, (self.row, self.col), self.val)
        return out

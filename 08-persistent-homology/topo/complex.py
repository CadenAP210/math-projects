"""Simplicial complexes and the Vietoris–Rips filtration.

A simplex is a sorted tuple of vertex indices. The Vietoris–Rips complex at scale r contains every simplex whose
vertices are pairwise within distance r, so a simplex enters the filtration at the length of its longest edge.
Simplices are ordered by (value, dimension, vertices): every face then comes before its cofaces, which makes the
order a valid filtration for the boundary-matrix algorithms.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np


def pairwise(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    sq = (X * X).sum(axis=1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0.0)
    np.fill_diagonal(D2, 0.0)
    return np.sqrt(D2)


@dataclass
class Filtration:
    simplices: list            # tuples, in filtration order
    values: np.ndarray         # filtration value of each simplex
    dims: np.ndarray
    index: dict = field(default_factory=dict)  # simplex → position

    def __post_init__(self):
        if not self.index:
            self.index = {s: i for i, s in enumerate(self.simplices)}

    def __len__(self):
        return len(self.simplices)

    def count(self, dim: int) -> int:
        return int((self.dims == dim).sum())


def from_simplices(simplices, values=None) -> Filtration:
    """A filtration from explicit simplices (closed under faces automatically). Without values, everything is at 0."""
    closed: dict = {}
    for s, v in zip(simplices, values if values is not None else [0.0] * len(simplices)):
        s = tuple(sorted(s))
        # every face enters no later than the simplex itself
        for k in range(1, len(s) + 1):
            for f in combinations(s, k):
                closed[f] = min(closed.get(f, np.inf), v)
    order = sorted(closed, key=lambda s: (closed[s], len(s), s))
    return Filtration(order, np.array([closed[s] for s in order]), np.array([len(s) - 1 for s in order]))


def rips(X=None, max_dim: int = 2, max_radius: float = np.inf, D=None) -> Filtration:
    """Vietoris–Rips filtration of a point cloud (or a distance matrix D) up to `max_dim`-simplices.

    `max_radius` caps the scale; simplices longer than it are left out (their bars die at infinity instead)."""
    D = pairwise(X) if D is None else np.asarray(D, dtype=float)
    n = len(D)
    simplices: list = [(i,) for i in range(n)]
    values: list = [0.0] * n
    iu, ju = np.triu_indices(n, 1)
    keep = D[iu, ju] <= max_radius
    iu, ju = iu[keep], ju[keep]
    simplices += list(zip(iu.tolist(), ju.tolist()))
    values += D[iu, ju].tolist()
    A = D <= max_radius
    np.fill_diagonal(A, False)
    if max_dim >= 2:
        # triangles i<j<k: for each vertex i, the adjacent pairs among its later neighbours (one NumPy step per vertex)
        tri_parts, val_parts = [], []
        for i in range(n):
            N = np.nonzero(A[i, i + 1:])[0] + i + 1
            if len(N) < 2:
                continue
            sub = np.triu(A[np.ix_(N, N)], 1)
            a, b = np.nonzero(sub)
            j, k = N[a], N[b]
            tri_parts.append(np.c_[np.full(len(j), i), j, k])
            val_parts.append(np.maximum(np.maximum(D[i, j], D[i, k]), D[j, k]))
        if tri_parts:
            T = np.concatenate(tri_parts)
            simplices += list(map(tuple, T.tolist()))
            values += np.concatenate(val_parts).tolist()
    if max_dim >= 3:
        tris = [s for s in simplices if len(s) == 3]
        for i, j, k in tris:
            ls = np.nonzero(A[i, k + 1:] & A[j, k + 1:] & A[k, k + 1:])[0] + k + 1
            if len(ls):
                v = np.maximum.reduce([np.full(len(ls), max(D[i, j], D[i, k], D[j, k])), D[i, ls], D[j, ls], D[k, ls]])
                simplices += [(i, j, k, int(l)) for l in ls]
                values += v.tolist()
    dims = np.array([len(s) - 1 for s in simplices])
    values = np.asarray(values, dtype=float)
    order = np.lexsort((np.arange(len(simplices)), dims, values))
    return Filtration([simplices[o] for o in order], values[order], dims[order])


# --- triangulated spaces with known homology ---------------------------------------------------------------------

def circle(n: int = 6):
    return [(i, (i + 1) % n) for i in range(n)]


def sphere():
    """Boundary of the octahedron."""
    tris = []
    for a in (0, 1):
        for b in (2, 3):
            for c in (4, 5):
                tris.append((a, b, c))
    return tris


def _grid(n: int, glue):
    """Triangulate an n×n grid whose edges are glued by `glue(i, j) → vertex`."""
    tris = []
    for i in range(n):
        for j in range(n):
            a, b, c, d = glue(i, j), glue(i + 1, j), glue(i + 1, j + 1), glue(i, j + 1)
            tris += [(a, b, c), (a, c, d)]
    return tris


def torus(n: int = 3):
    return _grid(n, lambda i, j: (i % n) * n + (j % n))


def klein_bottle(n: int = 4):
    def glue(i, j):
        if i >= n:  # crossing the i-edge flips j
            i, j = i - n, (-j) % n
        return (i % n) * n + (j % n)

    return _grid(n, glue)


def projective_plane():
    """The 6-vertex (hemi-icosahedron) triangulation of RP²."""
    return [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5), (0, 5, 1), (1, 2, 4), (2, 3, 5), (3, 4, 1), (4, 5, 2), (5, 1, 3)]

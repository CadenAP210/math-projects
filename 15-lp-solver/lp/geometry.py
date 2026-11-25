"""Three-variable LPs as solid polytopes, for drawing what the two methods do.

A problem  maximize cᵀx  s.t.  Gx ≤ h  in ℝ³ has a feasible region that is a convex polyhedron: one face per
constraint, a vertex wherever three faces meet. The simplex method walks along its edges from vertex to
vertex. The interior-point method instead follows the central path, the curve of minimizers of

    t·(−cᵀx) − Σᵢ log(hᵢ − gᵢᵀx)

as t runs from 0 (the analytic centre, as far from every face as possible) to ∞ (the optimum).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, permutations, product

import numpy as np

from .model import GeneralLP


@dataclass
class Polytope:
    G: np.ndarray  # m × 3
    h: np.ndarray
    vertices: np.ndarray  # V × 3
    faces: list  # per constraint: list of vertex indices in cyclic order (empty if the face is degenerate)
    edges: list  # pairs of vertex indices


def polytope(G, h, tol: float = 1e-9) -> Polytope:
    G = np.asarray(G, dtype=float)
    h = np.asarray(h, dtype=float)
    m = len(h)
    pts, tight = [], []
    for i, j, k in combinations(range(m), 3):
        M = G[[i, j, k]]
        if abs(np.linalg.det(M)) < 1e-12:
            continue
        v = np.linalg.solve(M, h[[i, j, k]])
        if np.all(G @ v <= h + tol * (1 + np.abs(h))):
            pts.append(v)
    # Merge duplicates (degenerate vertices lie on more than three faces).
    verts: list[np.ndarray] = []
    for p in pts:
        if not any(np.linalg.norm(p - q) < 1e-7 * (1 + np.linalg.norm(q)) for q in verts):
            verts.append(p)
    V = np.array(verts)
    on = [set(np.flatnonzero(np.abs(G @ v - h) <= 1e-7 * (1 + np.abs(h)))) for v in V]
    faces = []
    for i in range(m):
        idx = [a for a in range(len(V)) if i in on[a]]
        if len(idx) < 3:
            faces.append([])
            continue
        P = V[idx]
        cen = P.mean(0)
        n = G[i] / np.linalg.norm(G[i])
        e1 = P[0] - cen
        e1 = e1 - n * (n @ e1)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        ang = np.arctan2((P - cen) @ e2, (P - cen) @ e1)
        faces.append([idx[a] for a in np.argsort(ang)])
    # An edge lies on two faces; the vertices on both, sorted along that line, are joined consecutively.
    edges = set()
    for i, j in combinations(range(m), 2):
        idx = [a for a in range(len(V)) if i in on[a] and j in on[a]]
        if len(idx) < 2:
            continue
        d = np.cross(G[i], G[j])
        if np.linalg.norm(d) < 1e-12:
            continue
        idx.sort(key=lambda a: V[a] @ d)
        edges.update((min(a, b), max(a, b)) for a, b in zip(idx, idx[1:]))
    return Polytope(G, h, V, faces, sorted(edges))


def central_path(G, h, c, n_points: int = 60, t_max: float = 1e7):
    """Points x*(t) on the central path of maximize cᵀx s.t. Gx ≤ h, from the analytic centre toward the optimum."""
    G = np.asarray(G, dtype=float)
    h = np.asarray(h, dtype=float)
    c = np.asarray(c, dtype=float)
    # A strictly feasible start: the centroid of the vertices is interior for a full-dimensional polytope.
    x = polytope(G, h).vertices.mean(0)
    path = []
    ts = np.concatenate([[0.0], np.geomspace(1e-3, t_max, n_points - 1)])
    scale = 1.0 / (np.abs(c).max() or 1.0)
    for t in ts:
        for _ in range(60):
            r = h - G @ x
            grad = -t * scale * c + G.T @ (1 / r)
            H = G.T @ (G / (r**2)[:, None])
            dx = -np.linalg.solve(H, grad)
            dec = float(-grad @ dx)
            # Backtrack to stay strictly inside.
            a = 1.0
            while np.any(h - G @ (x + a * dx) <= 0):
                a *= 0.5
            f = lambda z: -t * scale * c @ z - np.log(h - G @ z).sum()
            while f(x + a * dx) > f(x) - 0.25 * a * dec and a > 1e-12:
                a *= 0.5
            x = x + a * dx
            if dec < 1e-12:
                break
        path.append(x.copy())
    return np.array(path), ts


@dataclass
class Specimen:
    key: str
    title: str
    G: list
    h: list
    labels: list  # one label per face, crystal-style
    objective: list
    scale: list  # per-axis scale for display
    note: str


def _miller(v):
    """Write a face normal as a Miller index, with bars over negative digits: (1̄10)."""
    return "(" + "".join(f"{abs(int(a))}̄" if a < 0 else f"{int(a)}" for a in v) + ")"


def crystal() -> Specimen:
    """A crystal habit in the positive orthant: cube {100} + octahedron {111} + dodecahedron {110} faces."""
    centre = np.array([3.0, 3.0, 3.0])
    G, h, labels = [], [], []
    fams = [((1, 0, 0), 1.9), ((1, 1, 1), 2.6), ((1, 1, 0), 2.35)]
    for base, d in fams:
        family = {tuple(p * s for p, s in zip(perm, signs)) for perm in permutations(base) for signs in product((1, -1), repeat=3)}
        for v in sorted(family, reverse=True):
            n = np.array(v, dtype=float)
            G.append(list(v))
            h.append(float(n @ centre + d * np.linalg.norm(n)))
            labels.append(_miller(v))
    return Specimen(
        "crystal",
        "Crystal habit, 26 faces",
        G,
        h,
        labels,
        [1.0, 2.0, 3.0],
        [1, 1, 1],
        "Every face is one inequality nᵀx ≤ d, labelled by its normal n as a crystallographer would.",
    )


def klee_minty3() -> Specimen:
    G = [[1, 0, 0], [4, 1, 0], [8, 4, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]]
    h = [5, 25, 125, 0, 0, 0]
    return Specimen(
        "klee-minty",
        "Klee–Minty cube, n = 3",
        G,
        h,
        ["x₁ ≤ 5", "4x₁ + x₂ ≤ 25", "8x₁ + 4x₂ + x₃ ≤ 125", "x₁ ≥ 0", "x₂ ≥ 0", "x₃ ≥ 0"],
        [4, 2, 1],
        [1 / 5, 1 / 25, 1 / 125],
        "Axes rescaled by 5, 25 and 125 so the squashed cube looks like a cube. "
        "The largest-coefficient rule visits all eight corners.",
    )


def workshop() -> Specimen:
    """Winston's furniture workshop (Operations Research, §6.3): desks, tables and chairs."""
    G = [[8, 6, 1], [4, 2, 1.5], [2, 1.5, 0.5], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1]]
    h = [48, 20, 8, 5, 0, 0, 0]
    return Specimen(
        "workshop",
        "Furniture workshop",
        G,
        h,
        ["lumber ≤ 48 ft", "finishing ≤ 20 h", "carpentry ≤ 8 h", "tables ≤ 5", "desks ≥ 0", "tables ≥ 0", "chairs ≥ 0"],
        [60, 30, 20],
        [1 / 4, 1 / 5, 1 / 10],
        "Profit $60 a desk, $30 a table, $20 a chair, against limited lumber and labour.",
    )


SPECIMENS = {"crystal": crystal, "klee-minty": klee_minty3, "workshop": workshop}


def as_general(G, h, c) -> GeneralLP:
    """maximize cᵀx s.t. Gx ≤ h, with x free; rows of the form −xⱼ ≤ 0 become bounds instead."""
    G = [list(r) for r in G]
    lo = [None, None, None]
    keep_A, keep_b, kept, bound_row = [], [], [], {}
    for i, (row, rhs) in enumerate(zip(G, h)):
        nz = [j for j, v in enumerate(row) if v != 0]
        if len(nz) == 1 and row[nz[0]] < 0 and rhs == 0:
            lo[nz[0]] = 0
            bound_row[nz[0]] = i
        else:
            keep_A.append(row)
            keep_b.append(rhs)
            kept.append(i)
    lo = [l if l is not None else -float("inf") for l in lo]
    F = lambda v: Fraction(str(v)) if isinstance(v, float) else Fraction(v)
    lp = GeneralLP(
        c=[F(v) for v in c],
        A=[[F(v) for v in r] for r in keep_A],
        senses=["<="] * len(keep_A),
        b=[F(v) for v in keep_b],
        lo=lo,
        maximize=True,
        names=["x", "y", "z"],
    )
    # Which face of the polytope each standard-form variable measures the distance to: slack sₖ belongs to
    # the k-th kept row, and a variable with bound 0 belongs to the face xⱼ = 0.
    lp.face_of = {f"s{k + 1}": i for k, i in enumerate(kept)} | {"xyz"[j]: i for j, i in bound_row.items()}
    return lp

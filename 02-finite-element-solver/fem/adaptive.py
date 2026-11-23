"""Adaptive refinement on the L-shaped domain.

The exact solution u = r^(2/3) sin(2θ/3) is harmonic (−Δu = 0) and vanishes on the two sides that meet at
the re-entrant corner. Its gradient blows up like r^(−1/3) there, so u is only in H^(1+2/3−ε): uniform
refinement converges at H¹ rate N^(−1/3) in the number of unknowns N, not N^(−1/2).

The loop is SOLVE → ESTIMATE → MARK → REFINE, marking with Dörfler's bulk criterion: the fewest elements
whose indicators carry a fraction θ of the total estimated error squared.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import geometry as G
from . import mesh as M
from . import poisson as P


def corner_exact(x, y):
    r = np.hypot(x, y)
    th = np.mod(np.arctan2(y, x), 2 * np.pi)
    return r ** (2 / 3) * np.sin(2 * th / 3)


def corner_grad(x, y):
    r = np.hypot(x, y)
    th = np.mod(np.arctan2(y, x), 2 * np.pi)
    # ∇u = (2/3) r^(−1/3) (sin(2θ/3) r̂ + cos(2θ/3) θ̂); with r̂ = (cos θ, sin θ), θ̂ = (−sin θ, cos θ) the
    # angle-difference formulas give (2/3) r^(−1/3) (sin(−θ/3), cos(θ/3)).
    c = (2 / 3) * r ** (-1 / 3)
    return c * np.sin(-th / 3), c * np.cos(th / 3)


def dorfler(eta: np.ndarray, theta: float) -> np.ndarray:
    order = np.argsort(eta)[::-1]
    cum = np.cumsum(eta[order] ** 2)
    k = int(np.searchsorted(cum, theta * cum[-1])) + 1
    return order[:k]


@dataclass
class Step:
    mesh: M.Mesh
    u: np.ndarray
    eta: np.ndarray
    marked: np.ndarray
    dofs: int
    err_h1: float
    err_l2: float
    estimate: float


def step(mesh: M.Mesh, theta: float | None) -> Step:
    s = P.solve(mesh, None, g=corner_exact)
    eta = P.estimate(mesh, s.u)
    l2, h1 = P.errors(mesh, s.u, corner_exact, corner_grad)
    marked = dorfler(eta, theta) if theta is not None else np.arange(mesh.n_elems)
    return Step(mesh, s.u, eta, marked, int(s.free.sum()), h1, l2, float(np.sqrt((eta**2).sum())))


def adaptive(max_dofs: int = 20000, theta: float = 0.5, h0: float = 0.25):
    mesh = M.label_longest_edge(G.mesh_domain(G.l_shape(), h0))
    out = []
    while True:
        st = step(mesh, theta)
        out.append(st)
        if st.dofs >= max_dofs:
            return out
        mesh = M.bisect(mesh, st.marked)


def uniform(max_dofs: int = 20000, h0: float = 0.25):
    mesh = G.mesh_domain(G.l_shape(), h0)
    out = []
    while True:
        out.append(step(mesh, None))
        if out[-1].dofs >= max_dofs:
            return out
        mesh = M.refine_uniform(mesh)


def rate(dofs, err) -> float:
    """Least-squares slope of log err against log N."""
    return float(np.polyfit(np.log(dofs), np.log(err), 1)[0])

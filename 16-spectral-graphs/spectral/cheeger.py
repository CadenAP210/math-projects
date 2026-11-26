"""The Cheeger inequality, measured.

The conductance of a set S is φ(S) = cut(S) / min(vol S, vol V∖S), where vol is the sum of degrees, and the
conductance of the graph is φ(G) = min over S of φ(S). With λ₂ the second smallest eigenvalue of the normalized
Laplacian 𝓛 = I − D^(−1/2) A D^(−1/2),

    λ₂ / 2  ≤  φ(G)  ≤  √(2 λ₂).

The lower bound: plug the ±-weighted indicator of the best set into the Rayleigh quotient for λ₂. The upper bound is
constructive: some sweep cut of D^(−1/2) v₂ (sort vertices by it and try every prefix) already has conductance at
most √(2 λ₂). So the inequality also certifies that the sweep found a cut within a square root of the best.

Finding φ(G) exactly is NP-hard, so the check enumerates all 2ⁿ⁻¹ sets for graphs up to about 20 vertices.
"""

from __future__ import annotations

import numpy as np

from .cluster import fiedler, sweep_cut
from .graph import Graph


def exact_conductance(g: Graph, chunk: int = 1 << 15):
    """φ(G) by enumerating every set S that leaves out vertex n − 1 (S and its complement have the same
    conductance). Returns (φ, members of a best S)."""
    n = g.n
    if n > 24:
        raise ValueError("enumeration is for small graphs")
    e = g.edges()
    w = g.data[g.rows < g.indices]
    deg = g.degree
    total = deg.sum()
    bits = (1 << np.arange(n - 1)).astype(np.int64)
    best, best_mask = np.inf, 0
    count = 1 << (n - 1)
    for start in range(1, count, chunk):
        masks = np.arange(start, min(start + chunk, count), dtype=np.int64)
        member = (masks[:, None] & bits[None, :]) != 0  # chunk × (n − 1); vertex n − 1 is always outside
        member = np.concatenate([member, np.zeros((len(masks), 1), bool)], 1)
        vol = member @ deg
        cut = (member[:, e[:, 0]] != member[:, e[:, 1]]) @ w
        denom = np.minimum(vol, total - vol)
        with np.errstate(divide="ignore", invalid="ignore"):
            phi = np.where(denom > 0, cut / denom, np.inf)
        i = int(np.argmin(phi))
        if phi[i] < best:
            best, best_mask = float(phi[i]), int(masks[i])
    members = np.flatnonzero([(best_mask >> i) & 1 for i in range(n)])
    return best, members


def check(g: Graph, exact: bool = True, rng=None) -> dict:
    """λ₂, the sweep cut's conductance, φ(G) if small enough, and whether both bounds hold."""
    lam, v = fiedler(g, rng=rng)
    if g.n <= 12:  # Lanczos on tiny graphs is fine, but a dense check is cheaper and exact
        ev = np.linalg.eigvalsh(g.laplacian_dense(normalized=True))
        lam = float(ev[1])
    _, phi_sweep, _ = sweep_cut(g, v)
    out = {"n": g.n, "m": g.m, "lambda2": lam, "sweep": phi_sweep, "lower": lam / 2, "upper": float(np.sqrt(2 * lam))}
    if exact and g.n <= 22:
        phi, _ = exact_conductance(g)
        out["phi"] = phi
        out["holds"] = bool(lam / 2 <= phi + 1e-12 and phi <= np.sqrt(2 * lam) + 1e-12 and phi <= phi_sweep + 1e-12)
    out["sweep_within_upper"] = bool(phi_sweep <= np.sqrt(2 * lam) + 1e-12)
    return out

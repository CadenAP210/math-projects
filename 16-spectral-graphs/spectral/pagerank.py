"""PageRank by power iteration, with dangling nodes handled explicitly.

A random surfer on page i follows one of its out-links at random with probability α and otherwise jumps to a page
drawn from the teleport distribution v. A page with no out-links (a dangling node) has nowhere to go, so its row
of the link matrix is empty and probability would leak out of the system. Here a surfer on a dangling page jumps
according to v (or to a separate distribution w). The resulting matrix is

    S = D_out⁻¹ A  with each dangling row replaced by w,      G = α S + (1 − α) 1 vᵀ.

G is row-stochastic with every entry positive, so by the Perron–Frobenius theorem it has a unique stationary
distribution π (πᵀG = πᵀ, π > 0, Σπ = 1), and every other eigenvalue has |λ| < 1. Power iteration xₖ₊₁ᵀ = xₖᵀG
converges to it. In the L1 norm the map is a contraction with factor α: two distributions differ by a vector e with
Σe = 0, and eᵀG = α eᵀS because eᵀ1 vᵀ = 0, and ‖eᵀS‖₁ ≤ ‖e‖₁ since S is stochastic. So ‖xₖ − π‖₁ ≤ 2 αᵏ.

The true asymptotic rate is |λ₂(G)|. Haveliwala and Kamvar (2003) showed λ₂(G) = α λ₂(S), and that |λ₂(G)| = α
exactly when S has at least two closed (irreducible) classes: sets of pages the surfer can never leave by following
links. On the web there are many, so the rate is α. On an undirected connected graph S is irreducible, and the rate
can be smaller.
"""

from __future__ import annotations

import numpy as np

from .graph import Graph


def pagerank(g: Graph, alpha: float = 0.85, v=None, w=None, tol: float = 1e-12, max_iter: int = 1000,
             exact=None, dangling: str = "teleport"):
    """Power iteration. Returns (π, history) where history has 'delta' (‖xₖ₊₁ − xₖ‖₁ each step), 'mass' (Σx before
    renormalizing) and, if `exact` is given, 'error' (‖xₖ − exact‖₁).

    dangling: 'teleport' sends a dangling page's surfer according to w (default v), which keeps G stochastic.
              'leak' drops that probability. The vector then settles at a total below 1 (about 0.54 on the
              political blogs). Renormalized at the end it equals the 'teleport' answer with w = v: the leaky fixed
              point x = αSᵀx + (1 − α)v is (Σx) times π, which is why leaking is a classic silent bug rather than a
              loud one. With any other w the answers differ.
    """
    n = g.n
    v = np.full(n, 1 / n) if v is None else np.asarray(v, float) / np.sum(v)
    w = v if w is None else np.asarray(w, float) / np.sum(w)
    dangle = g.out_degree == 0
    inv = np.where(dangle, 0.0, 1 / np.where(dangle, 1, g.out_degree))
    x = v.copy()
    hist = {"delta": [], "mass": [], "error": []}
    for _ in range(max_iter):
        y = alpha * g.rmatvec(x * inv)  # xᵀ D⁻¹A, written as Aᵀ(D⁻¹x)
        lost = x[dangle].sum()
        if dangling == "teleport":
            y += alpha * lost * w
        # With teleporting the total stays 1. With leaking it settles below 1: each step loses α·(mass on
        # dangling pages) and the constant (1 − α)v puts back a fixed amount.
        y += (1 - alpha) * v
        hist["mass"].append(float(y.sum()))
        delta = float(np.abs(y - x).sum())
        x = y
        hist["delta"].append(delta)
        if exact is not None:
            hist["error"].append(float(np.abs(x / x.sum() - exact).sum()))
        if delta < tol:
            break
    return x / x.sum(), hist


def google_dense(g: Graph, alpha: float = 0.85, v=None) -> np.ndarray:
    """The full Google matrix G (rows sum to 1), for small graphs and checks."""
    n = g.n
    v = np.full(n, 1 / n) if v is None else np.asarray(v, float) / np.sum(v)
    s = g.dense()
    d = s.sum(1)
    s[d > 0] /= d[d > 0, None]
    s[d == 0] = v
    return alpha * s + (1 - alpha) * np.outer(np.ones(n), v)


def pagerank_exact(g: Graph, alpha: float = 0.85, v=None) -> np.ndarray:
    """π from the linear system πᵀ (I − α S) = (1 − α) vᵀ, solved densely. For checks on graphs up to a few
    thousand vertices."""
    n = g.n
    v = np.full(n, 1 / n) if v is None else np.asarray(v, float) / np.sum(v)
    gm = google_dense(g, 1.0, v)  # S with dangling rows = v
    pi = np.linalg.solve((np.eye(n) - alpha * gm).T, (1 - alpha) * v)
    return pi / pi.sum()


def closed_classes(g: Graph) -> list[dict]:
    """The closed classes of S: strongly connected components with no link leaving them. A dangling page links
    (through w) to every page, so a class containing one is never closed. Returns each class's size and period,
    the gcd of its cycle lengths. An irreducible stochastic block with period p has the p-th roots of unity as
    eigenvalues, so the spectrum of S touches the unit circle at a point other than 1 when there are two or more
    closed classes or any closed class has period above 1. Then |λ₂(G)| = α exactly."""
    comp = g.strongly_connected()
    k = comp.max() + 1
    leaves = np.zeros(k, bool)
    out = comp[g.rows] != comp[g.indices]
    leaves[comp[g.rows[out]]] = True
    leaves[comp[g.out_degree == 0]] = True
    classes = []
    for c in np.flatnonzero(~leaves):
        members = np.flatnonzero(comp == c)
        classes.append({"size": len(members), "period": _period(g, members), "members": members})
    return classes


def _period(g: Graph, members: np.ndarray) -> int:
    """gcd of the cycle lengths in a strongly connected set: BFS levels from one vertex, then the gcd of
    level(u) + 1 − level(v) over its internal edges u → v."""
    if len(members) == 1:
        return 0  # a single page with no self-link has no cycles; it would be dangling, so this doesn't occur
    inside = np.zeros(g.n, bool)
    inside[members] = True
    level = np.full(g.n, -1)
    level[members[0]] = 0
    frontier = [members[0]]
    while frontier:
        nxt = []
        for u in frontier:
            for v in g.neighbors(u):
                if inside[v] and level[v] < 0:
                    level[v] = level[u] + 1
                    nxt.append(v)
        frontier = nxt
    sel = inside[g.rows] & inside[g.indices]
    diffs = level[g.rows[sel]] + 1 - level[g.indices[sel]]
    return int(np.gcd.reduce(np.abs(diffs))) if len(diffs) else 0


def predicts_alpha(classes: list[dict]) -> bool:
    """True when the closed classes force |λ₂(G)| = α."""
    return len(classes) >= 2 or any(c["period"] > 1 for c in classes)


def second_eigenvalue(g: Graph, alpha: float = 0.85) -> float:
    """|λ₂(G)| from the dense spectrum of G. For graphs up to a few thousand vertices."""
    ev = np.linalg.eigvals(google_dense(g, alpha))
    mags = np.sort(np.abs(ev))[::-1]
    return float(mags[1])


def google_operator(g: Graph, alpha: float = 0.85, v=None):
    """x ↦ Gᵀx without forming G, for Arnoldi. Gᵀ has the same eigenvalues as G."""
    n = g.n
    v = np.full(n, 1 / n) if v is None else np.asarray(v, float) / np.sum(v)
    dangle = g.out_degree == 0
    inv = np.where(dangle, 0.0, 1 / np.where(dangle, 1, g.out_degree))

    def op(x):
        return alpha * (g.rmatvec(x * inv) + x[dangle].sum() * v) + (1 - alpha) * x.sum() * v

    return op


def second_eigenvalue_arnoldi(g: Graph, alpha: float = 0.85, steps: int = 120, rng=None) -> complex:
    """λ₂(G) from Arnoldi on Gᵀ, for graphs too large for a dense eigendecomposition. The Ritz value of largest
    magnitude after 1 is returned."""
    from .eigen import arnoldi

    ev = arnoldi(google_operator(g, alpha), g.n, steps=steps, rng=rng)
    return complex(ev[1])


def measured_rate(errors, skip: int = 5, floor: float = 1e-13) -> float:
    """Geometric rate of a convergence history: the slope of log error over the steps after `skip`, ignoring
    values below `floor` (round-off)."""
    e = np.asarray(errors, float)
    k = np.arange(len(e))
    keep = (k >= skip) & (e > floor)
    if keep.sum() < 3:
        return float("nan")
    slope = np.polyfit(k[keep], np.log(e[keep]), 1)[0]
    return float(np.exp(slope))


def ranking(scores: np.ndarray) -> np.ndarray:
    return np.argsort(-scores, kind="stable")

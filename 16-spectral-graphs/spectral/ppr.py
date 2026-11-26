"""Personalized PageRank: random walks with restart from a seed, computed three ways.

A walker starts at seed s. At each step it follows a random edge with probability α and otherwise jumps back to s.
The long-run share of time it spends at each vertex is the personalized PageRank vector p_s, the PageRank of
the previous module with the teleport distribution v = e_s. Equivalently p_s is where a walk of geometric length
ends: P(length = k) = (1 − α) αᵏ.

    power iteration   the global answer, O(m) per step for every vertex
    Monte Carlo       run R walks of geometric length and count where they end; error about √(p(1 − p)/R)
    push              (Andersen, Chung and Lang, 2006) keep an estimate p and a residual r with r = e_s at the
                      start. Pushing vertex u moves (1 − α) r_u into p_u and spreads α r_u over u's neighbours.
                      The invariant  p_s = p + Σᵤ r_u p_u  holds throughout, and pushes stop once every r_u < ε d_u.
                      On an undirected graph d_u p_u(v) = d_v p_v(u), which turns the invariant into
                      0 ≤ p_s(v) − p(v) ≤ ε d_v. Each push of u removes at least (1 − α) ε d_u of residual mass,
                      so the total work Σ d_u over pushes is at most 1 / ((1 − α) ε), whatever the size of the graph.

Sorting vertices by p(v)/d_v and sweeping gives a cluster around the seed whose conductance is guaranteed close to
the best one near s, again by a Cheeger-type argument.
"""

from __future__ import annotations

import numpy as np

from .cluster import prefix_conductance
from .graph import Graph
from .pagerank import pagerank


def ppr_power(g: Graph, seeds, alpha: float = 0.85, tol: float = 1e-12):
    v = np.zeros(g.n)
    v[np.atleast_1d(seeds)] = 1
    p, hist = pagerank(g, alpha=alpha, v=v, tol=tol, max_iter=10000)
    return p, len(hist["delta"])


def ppr_monte_carlo(g: Graph, seed: int, walks: int, alpha: float = 0.85, rng=None):
    """Endpoints of `walks` walks of geometric length from the seed, all simulated at once. Returns the
    estimate and the total number of steps taken."""
    rng = np.random.default_rng(0) if rng is None else rng
    pos = np.full(walks, seed, dtype=np.int64)
    alive = np.ones(walks, bool)
    steps = 0
    deg = np.diff(g.indptr)
    while alive.any():
        idx = np.flatnonzero(alive)
        stop = rng.random(len(idx)) >= alpha
        alive[idx[stop]] = False
        go = idx[~stop]
        d = deg[pos[go]]
        stuck = d == 0  # a dangling vertex sends the walker back to the seed
        pos[go[stuck]] = seed
        mv = go[~stuck]
        k = (rng.random(len(mv)) * deg[pos[mv]]).astype(np.int64)
        pos[mv] = g.indices[g.indptr[pos[mv]] + k]
        steps += len(go)
    return np.bincount(pos, minlength=g.n) / walks, steps


def ppr_push(g: Graph, seed: int, alpha: float = 0.85, eps: float = 1e-4, record: bool = False):
    """Andersen–Chung–Lang push with a FIFO queue. Returns (p, info) with info['work'] = Σ d_u over pushes,
    info['pushes'], info['touched'] (vertices with nonzero p or r) and, if record, the order of pushes."""
    deg = g.degree
    p = np.zeros(g.n)
    r = np.zeros(g.n)
    r[seed] = 1.0
    queue = [seed]
    queued = np.zeros(g.n, bool)
    queued[seed] = True
    work = 0.0
    pushes = 0
    order = []
    head = 0
    indptr, indices, data = g.indptr, g.indices, g.data
    while head < len(queue):
        u = queue[head]
        head += 1
        queued[u] = False
        ru = r[u]
        if ru < eps * deg[u]:
            continue
        p[u] += (1 - alpha) * ru
        r[u] = 0.0
        nb = indices[indptr[u]:indptr[u + 1]]
        r[nb] += alpha * ru * data[indptr[u]:indptr[u + 1]] / deg[u]
        work += deg[u]
        pushes += 1
        if record:
            order.append(int(u))
        for v in nb[(r[nb] >= eps * deg[nb]) & ~queued[nb]].tolist():
            queued[v] = True
            queue.append(v)
    info = {"work": work, "pushes": pushes, "touched": int(((p > 0) | (r > 0)).sum()), "residual": r}
    if record:
        info["order"] = order
    return p, info


def local_cluster(g: Graph, seed: int, alpha: float = 0.85, eps: float = 1e-4, max_size: int | None = None):
    """The sweep cut of p/d from push, over the vertices push reached: a low-conductance set around the seed,
    found without touching the rest of the graph. max_size limits the sweep to small sets, since the lowest
    conductance overall is often a cut through the middle of the graph. Returns (members, conductance, prefix
    conductances, info)."""
    p, info = ppr_push(g, seed, alpha, eps)
    support = np.flatnonzero(p > 0)
    order = support[np.argsort(-(p[support] / g.degree[support]), kind="stable")]
    phi = prefix_conductance(g, order)
    # A set and its complement have the same conductance; the local cluster is the side with the seed, so the
    # sweep stops once the set holds half the total degree.
    vol = np.cumsum(g.degree[order])
    allowed = vol <= g.degree.sum() / 2
    if max_size:
        allowed[max_size:] = False
    allowed[0] = True
    best = int(np.argmin(np.where(allowed, phi, np.inf)))
    return order[:best + 1], float(phi[best]), phi, info

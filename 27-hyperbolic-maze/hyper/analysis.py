"""The measurements behind the page."""

from __future__ import annotations

import numpy as np

from . import maze as Z
from . import mobius as mb
from . import transport as tr
from .tiling import build, corner_ids, generators


# ---- growth ----

def growth(p=7, q=3, layers=9):
    T = build(p, q, layers)
    counts = T.layer_counts()
    total = np.cumsum(counts)
    return {"p": p, "q": q, "counts": counts.tolist(), "ratios": (counts[2:] / counts[1:-1]).tolist(),
            "edge_share": (counts / total).tolist()}


def flat_edge_share(rooms):
    nbr, edge, centre, boundary, _ = Z.square_disc(rooms)
    return float(boundary.mean()), len(nbr)


# ---- area ----

def heptagon_area(p=7, q=3):
    T = build(p, q, 0)
    return mb.polygon_area(T.corners()[0]), (p - 2) * np.pi - p * 2 * np.pi / q


def random_triangles(n, rng, spread=3.0):
    """Random geodesic triangles: integrated area against pi minus the angle sum."""
    rows = []
    for _ in range(n):
        d = rng.exponential(spread / 2, 3)
        z = np.tanh(d / 2) * np.exp(1j * rng.uniform(0, 2 * np.pi, 3))
        # put a point inside the triangle at 0 (the Klein centroid is inside), then integrate
        c = mb.from_klein(mb.to_klein(z).mean())
        w = mb.apply(mb.moving(-c), z)
        if np.imag(np.conj(w[1] - w[0]) * (w[2] - w[0])) < 0:
            w = w[[0, 2, 1]]
        integ = mb.polygon_area(w)
        gb = mb.triangle_area(*w)
        rows.append((gb, integ))
    return np.array(rows)


# ---- random walk ----

def walk_exact(layers=9):
    """Exact return probabilities and mean distance (in doors) for the walker who picks a door at random.

    A walk of n <= layers steps never leaves the generated region, so the numbers are exact."""
    T = build(7, 3, layers)
    v = np.zeros(T.n)
    v[0] = 1
    ret, mean_layer = [], []
    for n in range(1, layers + 1):
        w = np.zeros(T.n)
        for k in range(7):
            ok = T.nbr[:, k] >= 0
            np.add.at(w, T.nbr[ok, k], v[ok] / 7)
        v = w
        ret.append(float(v[0]))
        mean_layer.append(float(v @ T.layer))
    return {"return": ret, "mean_layer": mean_layer}


def flat_walk(n_max):
    from math import comb
    ret, mean = [], []
    for n in range(1, n_max + 1):
        ret.append((comb(n, n // 2) / 2 ** n) ** 2 if n % 2 == 0 else 0.0)
    return ret


def walk_speed(steps=4000, walkers=200, rng=None):
    """Hyperbolic distance from the start after n random steps, by multiplying random generators A^k B.

    No tiling is needed: the walk is a random product in the triangle group, and cosh d = |a|^2 + |b|^2.
    The matrices are rescaled now and then so they never overflow; the log of the scale is kept."""
    rng = rng or np.random.default_rng(0)
    A, B = generators(7, 3)
    steps_m = [mb.compose(mb.rotation(2 * np.pi * k / 7), B) for k in range(7)]
    sa = np.array([s[0] for s in steps_m])
    sb = np.array([s[1] for s in steps_m])
    a = np.ones(walkers, complex)
    b = np.zeros(walkers, complex)
    logscale = np.zeros(walkers)
    marks = np.unique(np.geomspace(1, steps, 40).astype(int))
    out = []
    for n in range(1, steps + 1):
        k = rng.integers(7, size=walkers)
        a, b = a * sa[k] + b * np.conj(sb[k]), a * sb[k] + b * np.conj(sa[k])
        s = np.abs(a)
        a, b = a / s, b / s
        logscale += np.log(s)
        if n in marks:
            # cosh d = S = |a|^2 + |b|^2 with the scale restored; with L = log S,
            # d = arccosh(S) = L + log(1 + sqrt(1 - e^(-2L))), which never overflows
            L = 2 * logscale + np.log1p(np.abs(b) ** 2)
            d = L + np.log1p(np.sqrt(np.maximum(1 - np.exp(-2 * L), 0)))
            out.append((int(n), float(d.mean()), float(d.std())))
    tail = np.array(out[-10:])
    v = np.polyfit(tail[:, 0], tail[:, 1], 1)[0]
    return {"marks": out, "speed": float(v)}


# ---- mazes ----

def maze_shapes(rings=6, seeds=8):
    T = build(7, 3, rings)
    g = Z.Graph(T.nbr, T.nbr_edge)
    ring = np.where(T.layer == rings)[0]
    nbr, edge, c, bd, _ = Z.square_disc(T.n)
    gf = Z.Graph(nbr, edge)
    flat_ring = np.where(bd)[0]
    flat_radius = np.sqrt(len(nbr) / np.pi)
    rows = []
    for name, f in Z.ALGORITHMS.items():
        for world, graph, src, rg, radius in (("hyperbolic", g, 0, ring, rings), ("flat", gf, c, flat_ring, flat_radius)):
            acc = []
            for s in range(seeds):
                d = f(graph, np.random.default_rng(s), src)
                acc.append(Z.stats(graph, d, src, rg))
            m = {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}
            m.update(algorithm=name, world=world, radius=float(radius), stretch=m["to_ring_mean"] / radius)
            rows.append(m)
    return rows


# ---- holonomy ----

def holonomy_trials(n=1500, rings=6, rng=None):
    rng = rng or np.random.default_rng(0)
    T = build(7, 3, rings)
    _, pos = corner_ids(T)
    rows = []
    for _ in range(n):
        t = 0
        ex, tiles = [], [0]
        for _ in range(int(rng.integers(2, 16))):
            k = int(rng.integers(7))
            u = T.nbr[t, k]
            if u < 0 or T.layer[u] >= rings:
                continue
            ex.append(k)
            t = u
            tiles.append(t)
        while t != 0:
            k = int(np.flatnonzero(T.nbr[t] == T.parent[t])[0])
            ex.append(k)
            t = T.nbr[t, k]
            tiles.append(t)
        if not ex:
            continue
        _, rule, composed = tr.carry(T, 0, ex)
        area, wn = tr.enclosed_area(T, tiles, pos)
        rows.append((len(ex), rule, composed, area, int(wn.sum())))
    return np.array(rows)


# ---- rounding ----

def drift(steps=100_000, rings=6, rng=None):
    """Walk at random inside the region, keeping the camera two ways: composing every step onto the previous
    camera, and reading the stored map of the room the walker is in. Report how far apart they drift."""
    rng = rng or np.random.default_rng(1)
    T = build(7, 3, rings)
    t = 0
    naive = T.M(0)
    renorm = T.M(0)
    marks = np.unique(np.geomspace(10, steps, 25).astype(int))
    out = []
    for n in range(1, steps + 1):
        k = int(rng.integers(7))
        u = T.nbr[t, k]
        if u < 0:
            continue
        j = T.nbr_edge[t, k]
        stepm = mb.compose(mb.rotation(2 * np.pi * k / 7), mb.compose(generators(7, 3)[1], mb.rotation(-2 * np.pi * j / 7)))
        naive = mb.compose(naive, stepm)
        renorm = mb.normalize(mb.compose(renorm, stepm))
        t = u
        if n in marks:
            exact = mb.origin_image(T.M(t))
            out.append((int(n), float(abs(mb.det(naive) - 1)), float(abs(mb.origin_image(naive) - exact)),
                        float(abs(mb.origin_image(renorm) - exact)),
                        float(mb.distance(mb.origin_image(naive), exact))))
    return out

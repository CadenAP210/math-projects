"""Endpoints the page calls inside Pyodide. Every result is JSON."""

from __future__ import annotations

import json
import time

import numpy as np

from topo import complex as cx
from topo import data
from topo.bottleneck import bottleneck
from topo.complex import from_simplices, pairwise, rips
from topo.homology import boundary_columns, persistence, rank_z2
from topo.mapper import mapper as run_mapper

_CACHE: dict = {}


def warm() -> dict:
    persistence(rips(data.circle(20), 2), True, 1, cycles=True)
    return {"ok": True}


def _bars(P, F, k: int, with_cycles: bool) -> list:
    out = []
    for b, d in P.pairs:
        if F.dims[b] != k or F.values[d] <= F.values[b]:
            continue
        bar = {"birth": float(F.values[b]), "death": float(F.values[d])}
        if with_cycles and k == 1:
            bar["cycle"] = [list(F.simplices[e]) for e in P.cycle(d)]
        out.append(bar)
    for b in P.essential:
        if F.dims[b] == k:
            out.append({"birth": float(F.values[b]), "death": None})
    out.sort(key=lambda x: -((x["death"] if x["death"] is not None else 1e9) - x["birth"]))
    return out


def _shape(name: str, n: int, sigma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if name == "circle":
        X = data.circle(n, 0.0, rng)
    elif name == "eight":
        X = data.figure_eight(n, 0.0, rng) - [0.0, 0.0]
    elif name == "two":
        X = np.r_[data.circle(n // 2, 0.0, rng, 0.75) - [1.05, 0], data.circle(n - n // 2, 0.0, rng, 0.75) + [1.05, 0]]
    elif name == "blob":
        X = rng.uniform(-1, 1, (4 * n, 2))
        X = X[(X**2).sum(1) <= 1][:n]
    else:
        raise ValueError(name)
    return X + sigma * rng.normal(size=X.shape)


def analyse(points: list | None = None, shape: str = "circle", n: int = 60, sigma: float = 0.05, seed: int = 1,
            max_radius: float = 3.0) -> dict:
    """Points (given, or sampled from a shape), their Rips edges, and the H₀/H₁ barcode with a loop for each H₁ bar."""
    X = np.asarray(points, float).reshape(-1, 2) if points is not None else _shape(shape, n, sigma, seed)
    if len(X) < 2:
        return {"points": X.tolist(), "edges": [], "h0": [{"birth": 0.0, "death": None}] * len(X), "h1": [], "ms": 0}
    t = time.perf_counter()
    F = rips(X, 2, max_radius=max_radius)
    P = persistence(F, True, 1, cycles=True)
    ms = (time.perf_counter() - t) * 1000
    D = pairwise(X)
    iu, ju = np.triu_indices(len(X), 1)
    keep = D[iu, ju] <= max_radius
    return {
        "points": X.tolist(),
        "edges": np.c_[iu[keep], ju[keep], D[iu, ju][keep]].tolist(),
        "h0": _bars(P, F, 0, False),
        "h1": _bars(P, F, 1, True),
        "simplices": len(F),
        "ms": ms,
    }


def compare(shape: str = "eight", n: int = 80, sigma: float = 0.1, seed: int = 1) -> dict:
    """A clean sample and the same points moved by noise: both diagrams, their bottleneck distance and its bound."""
    clean = _shape(shape, n, 0.0, seed)
    noisy = clean + sigma * np.random.default_rng(seed + 99).normal(size=clean.shape)
    out = {}
    for key, X in (("clean", clean), ("noisy", noisy)):
        F = rips(X, 2, max_radius=3.0)
        P = persistence(F, True, 1, cycles=True)
        out[key] = {"points": X.tolist(), "h1": _bars(P, F, 1, True)}
    a = np.array([[b["birth"], b["death"]] for b in out["clean"]["h1"]]).reshape(-1, 2)
    b = np.array([[x["birth"], x["death"]] for x in out["noisy"]["h1"]]).reshape(-1, 2)
    out["bottleneck"] = bottleneck(a, b)
    out["bound"] = float(np.abs(pairwise(clean) - pairwise(noisy)).max())
    return out


SPACES = {
    "circle": ("Circle", lambda: cx.circle(7)),
    "sphere": ("Sphere", cx.sphere),
    "torus": ("Torus", lambda: cx.torus(3)),
    "klein": ("Klein bottle", lambda: cx.klein_bottle(4)),
    "rp2": ("Projective plane", cx.projective_plane),
}


def space(name: str) -> dict:
    """Counts, boundary ranks and Betti numbers of a triangulated space, showing each step of β = n − rank − rank."""
    label, make = SPACES[name]
    F = from_simplices(make())
    cols = boundary_columns(F)
    top = int(F.dims.max())
    counts = [F.count(k) for k in range(top + 1)]
    ranks = [0] + [rank_z2([cols[i] for i in np.nonzero(F.dims == k)[0]]) for k in range(1, top + 1)] + [0]
    betti = [counts[k] - ranks[k] - ranks[k + 1] for k in range(top + 1)]
    return {"label": label, "counts": counts, "ranks": ranks[1 : top + 1], "betti": betti,
            "euler": sum((-1) ** k * c for k, c in enumerate(counts)), "triangles": [list(t) for t in make()]}


def digit(pixels: list) -> dict:
    X = np.asarray(pixels, float).reshape(-1, 2)
    t = time.perf_counter()
    F = rips(X, 2, max_radius=6.0)
    P = persistence(F, True, 1, cycles=True)
    h1 = _bars(P, F, 1, True)
    # bars still open at the 6-pixel cap are loops too (count_loops treats them the same way)
    return {"h1": h1, "loops": sum(1 for b in h1 if b["death"] is None or b["death"] - b["birth"] >= 1.0),
            "ms": (time.perf_counter() - t) * 1000}


def lorenz(tau: int = 3, embed: bool = True, landmarks: int = 200) -> dict:
    if "lorenz" not in _CACHE:
        _CACHE["lorenz"] = data.lorenz(8000, 0.01)[::4]
    L = _CACHE["lorenz"]
    cloud = data.delay_embed(L[:, 0], 3, tau) if embed else L
    t = time.perf_counter()
    P = cloud[data.maxmin(cloud, landmarks)]
    diam = float(pairwise(P).max())
    F = rips(P, 2, max_radius=0.45 * diam)
    R = persistence(F, True, 1, "cohomology")
    h1 = _bars(R, F, 1, False)
    trail = cloud[:: max(1, len(cloud) // 1500)]
    return {"trail": trail.tolist(), "landmarks": P.tolist(), "h1": h1, "diameter": diam,
            "ms": (time.perf_counter() - t) * 1000}


def mapper(shape: str = "lorenz", intervals: int = 12, overlap: float = 0.5) -> dict:
    if shape == "lorenz":
        if "lorenz" not in _CACHE:
            _CACHE["lorenz"] = data.lorenz(8000, 0.01)[::4]
        X = _CACHE["lorenz"][::2]
        lens = X[:, 2]
        view = X[:, [0, 2]]
    elif shape == "eight":
        X = data.figure_eight(400, 0.02, np.random.default_rng(3))
        lens, view = X[:, 1], X
    elif shape == "circle":
        X = data.circle(300, 0.03, np.random.default_rng(3))
        lens, view = X[:, 0], X
    else:
        raise ValueError(shape)
    G = run_mapper(X, lens, intervals, overlap)
    return {
        "points": view.tolist(),
        "lens": lens.tolist(),
        "nodes": [{"x": float(view[m, 0].mean()), "y": float(view[m, 1].mean()), "size": int(len(m)),
                   "lens": float(lens[m].mean()), "interval": int(G.interval[i])} for i, m in enumerate(G.nodes)],
        "edges": [list(e) for e in G.edges],
        "cycles": G.cycles(),
        "components": G.components(),
    }


ENDPOINTS = {"warm": warm, "analyse": analyse, "compare": compare, "space": space, "digit": digit,
             "lorenz": lorenz, "mapper": mapper}


def dispatch(fn: str, args_json: str) -> str:
    return json.dumps(ENDPOINTS[fn](**json.loads(args_json)))

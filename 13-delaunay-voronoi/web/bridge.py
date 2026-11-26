"""What the page calls. Every function takes JSON-able keyword arguments and returns JSON-able data."""

from __future__ import annotations

import base64
import json
import math
import time

import numpy as np

from geom import predicates, sampling
from geom.delaunay import Delaunay, GeometryError, empty_circle_violations
from geom.flips import angles, lawson, min_angle, sweep_triangulation
from geom.hull import convex_hull
from geom.terrain import GreedyMesh, grid_mesh, hillshade, load_terrain
from geom.voronoi import cells, circumcenters, colour

_TERRAIN: dict = {}
_STIPPLE: dict = {}
U = 2.0**-53


def _b64(arr) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.uint8).tobytes()).decode("ascii")


def _ms(t0: float) -> float:
    return round(1000 * (time.perf_counter() - t0), 1)


def _round(a, digits=5):
    return np.round(np.asarray(a, dtype=float), digits).ravel().tolist()


def warm():
    Delaunay(np.random.default_rng(0).random((50, 2)))
    return {"ok": True}


# ------------------------------------------------------------------------------------------------- window


def arch(aspect: float = 1.23, steps: int = 16) -> list[tuple[float, float]]:
    """The window's outline in page coordinates (x right, y down): a pointed equilateral arch of span 1 on
    straight jambs, total height `aspect`. Convex, listed with positive signed area as `cells` expects."""
    spring = math.sqrt(3) / 2
    pts = [(1.0, aspect), (0.0, aspect), (0.0, spring)]
    for t in np.linspace(0, math.pi / 3, steps)[1:]:  # left side: centred on the right jamb
        pts.append((1 - math.cos(t), spring - math.sin(t)))
    for t in np.linspace(math.pi / 3, 0, steps)[1:]:  # right side: centred on the left jamb
        pts.append((math.cos(t), spring - math.sin(t)))
    area = sum(pts[k][0] * pts[(k + 1) % len(pts)][1] - pts[(k + 1) % len(pts)][0] * pts[k][1] for k in range(len(pts)))
    return pts if area > 0 else pts[::-1]


def window(points, previous=None, circles: bool = False, aspect: float = 1.23):
    """The hero: Voronoi cells of the sites clipped to the arched window, a colouring, and the triangulation."""
    t0 = time.perf_counter()
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    dt = Delaunay(p)
    nb = dt.vertex_neighbors()
    polys = cells(dt, arch(aspect), neighbors=nb, as_lists=True)
    cols = colour(nb, previous=previous)
    tris = dt.triangles
    V, E, F = dt.euler()
    out = {
        "cells": [[round(c, 5) for xy in poly for c in xy] for poly in polys],
        "colours": cols,
        "triangles": tris.ravel().tolist(),
        "hull": convex_hull(p) if len(p) else [],
        "V": V, "E": E, "F": F, "duplicates": len(dt.duplicate_of),
    }
    if circles and len(tris):
        cc = circumcenters(p, tris)
        out["centres"] = _round(cc)
        out["radii"] = _round(np.linalg.norm(p[tris[:, 0]] - cc, axis=1))
    out["ms"] = _ms(t0)
    return out


def relax(points, iterations: int = 1, aspect: float = 1.23):
    """Lloyd steps inside the window. Reports how far the sites moved, so the page knows when to stop."""
    t0 = time.perf_counter()
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(p) < 2:
        return {"points": _round(p, 6), "moved": 0.0, "ms": _ms(t0)}
    start = p.copy()
    region = arch(aspect)
    for _ in range(int(iterations)):
        p, _, _ = sampling.lloyd_step(p, box=region)
    return {"points": _round(p, 6), "moved": float(np.abs(p - start).max()), "ms": _ms(t0)}


def scatter(kind: str = "white", n: int = 60, seed: int = 0):
    rng = np.random.default_rng(seed)
    if kind == "white":
        p = sampling.white(n, rng)
    elif kind == "poisson":
        p = sampling.poisson_disk(n, rng)
    elif kind == "disk":  # evenly spaced points inside a circle, with a ring of points on it
        q = sampling.poisson_disk(int(n * 1.6), rng)
        r = 0.75 * math.sqrt(2 / (math.sqrt(3) * n * 1.6))
        q = q[np.hypot(q[:, 0] - 0.5, q[:, 1] - 0.5) < 0.45 - 0.7 * r]
        k = int(2 * math.pi * 0.45 / r)
        th = np.arange(k) * 2 * np.pi / k
        p = np.vstack([np.c_[0.5 + 0.45 * np.cos(th), 0.5 + 0.45 * np.sin(th)], q])
    elif kind == "grid":
        k = max(2, int(round(math.sqrt(n))))
        g = (np.indices((k, k)).reshape(2, -1).T + 0.5) / k
        p = g[:, ::-1]
    else:
        raise ValueError(kind)
    return {"points": _round(np.clip(p, 0.002, 0.998), 6)}


# ------------------------------------------------------------------------------------------------- predicates


def kettner(size: int = 256, exact: bool = False):
    t0 = time.perf_counter()
    g = predicates.kettner_grid(int(size), exact=bool(exact))
    e = predicates.kettner_grid(int(size), exact=True) if not exact else g
    return {
        "size": int(size), "grid": _b64(g + 1),
        "wrong": int((g != e).sum()), "opposite": int(((g * e) < 0).sum()), "ms": _ms(t0),
    }


def _family(kind: str, rng):
    if kind == "line":
        t = 0.5 + rng.integers(0, 64, size=40) * U * 8
        p = np.c_[t, t + rng.integers(-2, 3, size=40) * U]
        return np.vstack([p, [[0.4, 0.6], [0.6, 0.4], [0.2, 0.1]]])
    if kind == "circle":
        th = rng.random(60) * 2 * np.pi
        return np.c_[np.cos(th), np.sin(th)] + 0.5
    g = np.array([[i, j] for i in range(8) for j in range(8)], float) * 1e-3 + 0.5
    return g + rng.integers(-1, 2, size=g.shape) * U


def trials(kind: str = "line", exact: bool = False, count: int = 50, seed: int = 0):
    """Triangulate `count` nearly degenerate inputs and sort the outcomes."""
    t0 = time.perf_counter()
    r = {"crashed": 0, "overlapping": 0, "not_delaunay": 0, "correct": 0}
    for s in range(seed, seed + int(count)):
        p = _family(kind, np.random.default_rng(s))
        try:
            dt = Delaunay(p, exact=bool(exact), seed=s)
        except (GeometryError, KeyError, IndexError, ValueError):
            r["crashed"] += 1
            continue
        if dt.check():
            r["overlapping"] += 1
        elif empty_circle_violations(p, dt.triangles):
            r["not_delaunay"] += 1
        else:
            r["correct"] += 1
    r["ms"] = _ms(t0)
    return r


# ------------------------------------------------------------------------------------------------- flips


def flips(points):
    """A sweep triangulation of the points and the Lawson flips that turn it into the Delaunay one, with the
    smallest angle after every flip."""
    t0 = time.perf_counter()
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    sweep = sweep_triangulation(p)
    final, fl = lawson(p, sweep, record=True)
    # Replay to get the minimum angle after each flip.
    tris = [tuple(t) for t in sweep]
    where = {frozenset(t): k for k, t in enumerate(tris)}
    mins = [min(angles(p, t)) for t in tris]
    trace = [min(mins)] if mins else []
    for a, b, c, d in fl:
        t = where.pop(frozenset((a, b, c)))
        s = where.pop(frozenset((b, a, d)))
        tris[t], tris[s] = (a, d, c), (d, b, c)
        where[frozenset(tris[t])], where[frozenset(tris[s])] = t, s
        mins[t], mins[s] = min(angles(p, tris[t])), min(angles(p, tris[s]))
        trace.append(min(mins))
    dt = Delaunay(p)
    same = {tuple(sorted(t)) for t in final} == {tuple(sorted(t)) for t in dt.triangles.tolist()}
    return {
        "sweep": [v for t in sweep for v in t], "flips": [v for f in fl for v in f],
        "min_angle": [round(a, 4) for a in trace], "delaunay_min_angle": round(min_angle(p, dt.triangles), 4),
        "same_as_bowyer_watson": same, "ms": _ms(t0),
    }


# ------------------------------------------------------------------------------------------------- terrain


def _terrain():
    if not _TERRAIN:
        z, metres = load_terrain()
        _TERRAIN.update(z=z, metres=metres, mesh=GreedyMesh(z), grids={})
    return _TERRAIN


def terrain_shade():
    s = _terrain()
    hs = hillshade(s["z"], s["metres"])
    return {"size": s["z"].shape[0], "shade": _b64(np.round(hs * 255)), "metres": s["metres"],
            "elevation": [float(s["z"].min()), float(s["z"].max())]}


def terrain_mesh(vertices: int = 500):
    """The greedy mesh with `vertices` vertices. Growing it continues the same run; shrinking replays the first
    `vertices` insertions, which give the same Delaunay triangulation of the same points."""
    t0 = time.perf_counter()
    s = _terrain()
    z, mesh = s["z"], s["mesh"]
    vertices = int(vertices)
    if mesh.vertices < vertices:
        mesh.run(vertices)
    if mesh.vertices == vertices:
        dt, surf = mesh.dt, mesh.surface()
    else:
        pts = np.column_stack([mesh.dt.x[:vertices], mesh.dt.y[:vertices]])
        sub = GreedyMesh.__new__(GreedyMesh)
        sub.z, sub.dt = z, Delaunay(pts, order="given")
        dt, surf = sub.dt, sub.surface()
    xs, ys = np.array(dt.x, int), np.array(dt.y, int)
    key = vertices
    if key not in s["grids"]:
        s["grids"][key] = grid_mesh(z, vertices).rms_error()
    err = surf - z
    return {
        "x": xs.tolist(), "y": ys.tolist(), "z": _round(z[ys, xs], 1), "triangles": dt.triangles.ravel().tolist(),
        "rms": float(np.sqrt(np.mean(err**2))), "max": float(np.abs(err).max()), "grid_rms": s["grids"][key],
        "error": _b64(np.clip(np.round(128 + 127 * err / 60), 0, 255)),
        "vertices": int(len(xs)), "ms": _ms(t0),
    }


# ------------------------------------------------------------------------------------------------- sampling


def blue_noise(kind: str = "white", n: int = 1024, seed: int = 0, iterations: int = 30):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    if kind == "white":
        p = sampling.white(n, rng)
    elif kind == "jittered":
        p = sampling.jittered(n, rng)
    elif kind == "poisson":
        p = sampling.poisson_disk(n, rng)
    elif kind == "lloyd":
        p = sampling.lloyd(sampling.white(n, rng), int(iterations))
    else:
        raise ValueError(kind)
    r, prof = sampling.radial_spectrum(p, 48)
    return {"points": _round(p, 5), "spectrum": _round(prof, 4), "nmd": sampling.normalized_min_distance(p),
            "count": len(p), "ms": _ms(t0)}


def stipple_start(n: int = 1500, seed: int = 0, size: int = 128):
    s = _terrain()
    hs = hillshade(s["z"], s["metres"])
    k = 256 // size
    small = hs.reshape(size, k, size, k).mean(axis=(1, 3))
    density = (1 - small) ** 2 + 0.002  # dark slopes get the dots
    rng = np.random.default_rng(seed)
    p = sampling.from_density(density, int(n), rng)
    _STIPPLE.update(points=p, density=density, k=0)
    return {"points": _round(p, 5), "k": 0}


def stipple_step(iterations: int = 1):
    t0 = time.perf_counter()
    s = _STIPPLE
    p = s["points"]
    for _ in range(int(iterations)):
        p = sampling.lloyd_step(p, density=s["density"])[0]
    s["points"] = p
    s["k"] += int(iterations)
    return {"points": _round(p, 5), "k": s["k"], "ms": _ms(t0)}


# ------------------------------------------------------------------------------------------------- constrained


def _ring(n, cx, cy, r, phase=0.0):
    th = phase + np.arange(n) * 2 * np.pi / n
    return np.c_[cx + r * np.cos(th), cy + r * np.sin(th)]


def lancet(arch_points: int = 8):
    """A pointed (Gothic) arch window with a round rose and two small trefoil-ish openings, in the unit square."""
    w, base, spring = 0.6, 0.06, 0.42
    x0, x1 = 0.5 - w / 2, 0.5 + w / 2
    # Each side of the arch is an arc centred on the opposite jamb at the springing line (an equilateral arch).
    right = [(x0 + w * np.cos(t), spring + w * np.sin(t)) for t in np.linspace(0, np.pi / 3, arch_points)]
    left = [(x1 - w * np.cos(t), spring + w * np.sin(t)) for t in np.linspace(np.pi / 3, 0, arch_points)][1:]
    outer = [(x0, base), (x1, base)] + right + left
    outer = [(x, 1 - y) for x, y in outer]  # page coordinates: y down
    rose = _ring(10, 0.5, 1 - 0.68, 0.11).tolist()
    lights = [_ring(8, 0.5 - 0.13, 1 - 0.3, 0.07, np.pi / 8).tolist(), _ring(8, 0.5 + 0.13, 1 - 0.3, 0.07, np.pi / 8).tolist()]
    return {"outer": [list(p) for p in outer], "holes": [rose] + lights}


def star(points: int = 5, outer: float = 0.46, inner: float = 0.2):
    """A star outline with a hexagonal hole: concave, so plain Delaunay cuts across many of its edges."""
    th = -np.pi / 2 + np.arange(2 * points) * np.pi / points
    r = np.where(np.arange(2 * points) % 2 == 0, outer, inner)
    ring = np.c_[0.5 + r * np.cos(th), 0.52 + r * np.sin(th)]
    return {"outer": ring.tolist(), "holes": [_ring(6, 0.5, 0.52, 0.08).tolist()]}


def cdt(outer=None, holes=None, fill: int = 80, seed: int = 0, shape: str = "star"):
    """Triangulate a polygon with holes: the boundary as constrained segments, plus evenly spread points inside."""
    t0 = time.perf_counter()
    if outer is None:
        preset = star() if shape == "star" else lancet()
        outer, holes = preset["outer"], preset["holes"]
    rings = [np.asarray(outer, float)] + [np.asarray(h, float) for h in (holes or [])]
    boundary = np.vstack(rings)
    rng = np.random.default_rng(seed)
    lo, hi = boundary.min(0), boundary.max(0)
    # Spread points over the bounding box at a density that leaves about `fill` of them in the shape. Taking a
    # prefix instead would bunch them up: dart throwing places points in a growing front, not at random.
    area = abs(_shoelace(rings[0])) - sum(abs(_shoelace(h)) for h in rings[1:])
    box_area = float(np.prod(hi - lo))
    extra = sampling.poisson_disk(max(8, min(4000, int(fill * box_area / max(area, 1e-12)))), rng)
    extra = lo + extra * (hi - lo)
    # Keep the extra points that are inside the outer ring and outside every hole (even-odd test).
    inside = np.zeros(len(extra), bool)
    for ring in rings:
        inside ^= _inside(extra, ring)
    # ...and not crowding the boundary, where they would make slivers against its edges.
    spacing = 0.75 * math.sqrt(2 / (math.sqrt(3) * len(extra))) * float((hi - lo).max())
    inside &= _distance_to_rings(extra, rings) > 0.5 * spacing
    pts = np.vstack([boundary, extra[inside]])
    plain = Delaunay(pts)
    dt = Delaunay(pts)
    start, segs = 0, []
    for ring in rings:
        m = len(ring)
        for k in range(m):
            segs.append((start + k, start + (k + 1) % m))
        start += m
    edges_plain = {tuple(e) for e in plain.edges().tolist()}
    missing = sum((min(a, b), max(a, b)) not in edges_plain for a, b in segs)
    for a, b in segs:
        dt.insert_segment(a, b)
    dom = dt.domain()
    return {
        "points": _round(pts, 5), "triangles": dt.triangles.ravel().tolist(), "inside": dom.astype(int).tolist(),
        "plain": plain.triangles.ravel().tolist(), "segments": [v for s in segs for v in s],
        "missing_in_plain": missing, "segments_total": len(segs), "valid": dt.check() == [] and dt.locally_delaunay(),
        "min_angle": round(min_angle(pts, dt.triangles[dom]), 2) if dom.any() else None, "ms": _ms(t0),
    }


def _shoelace(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * float(x @ np.roll(y, -1) - np.roll(x, -1) @ y)


def _distance_to_rings(q: np.ndarray, rings) -> np.ndarray:
    best = np.full(len(q), np.inf)
    for ring in rings:
        a, b = ring, np.roll(ring, -1, 0)
        ab = b - a
        t = np.clip(((q[:, None, :] - a[None]) * ab[None]).sum(-1) / (ab**2).sum(-1)[None], 0, 1)
        d = np.hypot(*(q[:, None, :] - (a[None] + t[..., None] * ab[None])).transpose(2, 0, 1))
        best = np.minimum(best, d.min(1))
    return best


def _inside(q: np.ndarray, ring: np.ndarray) -> np.ndarray:
    x, y = q[:, 0][:, None], q[:, 1][:, None]
    ax, ay = ring[:, 0][None, :], ring[:, 1][None, :]
    bx, by = np.roll(ring[:, 0], -1)[None, :], np.roll(ring[:, 1], -1)[None, :]
    cond = (ay > y) != (by > y)
    xint = ax + (y - ay) * (bx - ax) / np.where(by == ay, 1, by - ay)
    return (cond & (x < xint)).sum(1) % 2 == 1


def dispatch(fn: str, args_json: str) -> str:
    args = json.loads(args_json or "{}")
    return json.dumps(globals()[fn](**args), allow_nan=False)

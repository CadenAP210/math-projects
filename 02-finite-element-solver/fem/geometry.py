"""Domains and the mesher that turns them into starting triangulations.

A domain is an outer polygon (counter-clockwise) plus optional holes (any orientation). Every polygon side
gets its own boundary tag, numbered in order around the outer polygon and then around each hole.

Meshing is conforming Delaunay:
  1. split every side into pieces no longer than h;
  2. keep splitting any piece whose diametral circle contains another boundary point;
  3. fill the inside with a triangular lattice of spacing h, dropping lattice points that would encroach
     on a boundary piece;
  4. triangulate everything with Bowyer–Watson and throw away triangles whose centroid is outside.
A boundary piece with an empty diametral circle is always a Delaunay edge, so step 2 guarantees the
boundary appears in the mesh without a constrained triangulator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .delaunay import delaunay
from .mesh import Mesh, boundary_from_elems, edge_lookup


@dataclass
class Domain:
    outer: np.ndarray
    holes: list[np.ndarray] = field(default_factory=list)
    # tag -> projection onto a curved side, used when refinement adds boundary points.
    snap: dict[int, Callable[[np.ndarray], np.ndarray]] = field(default_factory=dict)

    def polygons(self):
        return [np.asarray(self.outer, float)] + [np.asarray(h, float) for h in self.holes]

    def sides(self):
        """(start, end, tag) for every side."""
        out, tag = [], 0
        for poly in self.polygons():
            for i in range(len(poly)):
                out.append((poly[i], poly[(i + 1) % len(poly)], tag))
                tag += 1
        return out

    def contains(self, pts) -> np.ndarray:
        pts = np.atleast_2d(pts)
        inside = _in_polygon(pts, self.polygons()[0])
        for hole in self.polygons()[1:]:
            inside &= ~_in_polygon(pts, hole)
        return inside


def _in_polygon(pts, poly) -> np.ndarray:
    """Even–odd rule."""
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % len(poly)]
        cross = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xs = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= cross & (x < xs)
    return inside


def signed_area(poly) -> float:
    p = np.asarray(poly, float)
    return 0.5 * float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))


def mesh_domain(domain: Domain, h: float, smooth: int = 4, max_splits: int = 2000) -> Mesh:
    # 1. Boundary pieces: (a, b, tag) with |b - a| <= h.
    pieces = []
    for a, b, tag in domain.sides():
        k = max(1, int(np.ceil(np.linalg.norm(b - a) / h - 1e-9)))
        s = np.linspace(0, 1, k + 1)
        pts = a + s[:, None] * (b - a)
        pieces += [(pts[i], pts[i + 1], tag) for i in range(k)]
    A = np.array([p[0] for p in pieces])
    B = np.array([p[1] for p in pieces])
    tags = np.array([p[2] for p in pieces])

    # 2. Split pieces encroached by other boundary points (near sharp corners or a hole close to a side).
    for _ in range(max_splits):
        pts = np.unique(np.round(np.vstack([A, B]), 12), axis=0)
        M, r2 = (A + B) / 2, ((B - A) ** 2).sum(1) / 4
        d2 = ((pts[None, :, :] - M[:, None, :]) ** 2).sum(2)
        enc = (d2 < r2[:, None] * (1 - 1e-9)).any(1)
        if not enc.any():
            break
        i = np.flatnonzero(enc)
        keep = ~enc
        A = np.concatenate([A[keep], A[i], M[i]])
        B = np.concatenate([B[keep], M[i], B[i]])
        tags = np.concatenate([tags[keep], tags[i], tags[i]])
    else:
        raise ValueError("the boundary has an angle too sharp to mesh")

    # 3. Interior lattice, rotated slightly so its rows don't line up with axis-parallel sides.
    lo, hi = domain.outer.min(0), domain.outer.max(0)
    ny = int(np.ceil((hi[1] - lo[1]) / (h * np.sqrt(3) / 2))) + 2
    nx = int(np.ceil((hi[0] - lo[0]) / h)) + 2
    J, I = np.mgrid[-1:ny, -1:nx]
    lat = np.column_stack([(I + 0.5 * (J % 2)).ravel() * h, J.ravel() * h * np.sqrt(3) / 2]) + lo + 0.17 * h
    lat = lat[domain.contains(lat)]
    if len(lat):
        M, r = (A + B) / 2, np.sqrt(((B - A) ** 2).sum(1)) / 2
        # Keep lattice points clear of every piece's diametral circle, with some margin for shape.
        far = np.ones(len(lat), bool)
        for start in range(0, len(M), 256):
            d = np.sqrt(((lat[:, None, :] - M[None, start:start + 256, :]) ** 2).sum(2))
            far &= (d > np.maximum(r[None, start:start + 256] * 1.0, 0.0) + 0.45 * h).all(1)
        lat = lat[far]

    # 4. Triangulate and keep the inside.
    bpts = np.vstack([A, B])
    bpts, inv = np.unique(np.round(bpts, 12), axis=0, return_inverse=True)
    inv = inv.ravel()
    segs = np.column_stack([inv[: len(A)], inv[len(A):]])
    nodes = np.vstack([bpts, lat])
    T = delaunay(nodes)
    cent = nodes[T].mean(1)
    T = T[domain.contains(cent)]
    used = np.unique(T)
    remap = -np.ones(len(nodes), np.int64)
    remap[used] = np.arange(len(used))
    nodes, T, segs = nodes[used], remap[T], remap[segs]

    bnd = boundary_from_elems(T)  # oriented with the domain on the left
    if len(bnd) != len(segs):
        raise ValueError("the triangulation's boundary doesn't match the domain's")
    idx = edge_lookup(np.sort(bnd, 1), segs)
    if (idx < 0).any():
        raise ValueError("a boundary piece did not come out in the triangulation")
    bnd_sorted = bnd[idx]
    mesh = Mesh(nodes, T.astype(np.int64), bnd_sorted.astype(np.int64), tags.astype(np.int64), dict(domain.snap))
    return laplace_smooth(mesh, smooth)


def laplace_smooth(mesh: Mesh, iterations: int) -> Mesh:
    """Move each interior node towards the average of its neighbours, keeping a step only if it makes the
    worst triangle better and turns none inside out."""
    interior = np.ones(mesh.n_nodes, bool)
    interior[mesh.boundary_nodes()] = False
    t = mesh.elems
    i = np.concatenate([t[:, 0], t[:, 1], t[:, 2], t[:, 0], t[:, 1], t[:, 2]])
    j = np.concatenate([t[:, 1], t[:, 2], t[:, 0], t[:, 2], t[:, 0], t[:, 1]])
    deg = np.bincount(i, minlength=mesh.n_nodes)
    for _ in range(iterations):
        avg = np.column_stack([np.bincount(i, mesh.nodes[j, k], mesh.n_nodes) for k in range(2)]) / deg[:, None]
        trial = mesh.copy()
        trial.nodes[interior] = avg[interior]
        if trial.areas().min() <= 0 or trial.quality().min() < mesh.quality().min():
            break
        mesh = trial
    return mesh


# ---------------------------------------------------------------------------
# The domains used in the project.
# ---------------------------------------------------------------------------

def unit_square() -> Domain:
    return Domain(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float))


def l_shape() -> Domain:
    """(−1, 1)² without the quadrant [0, 1) × (−1, 0]. Sides 0 and 5 meet at the re-entrant corner (0, 0)."""
    return Domain(np.array([[0, 0], [1, 0], [1, 1], [-1, 1], [-1, -1], [0, -1]], float))


def circle(c, r, n):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)])


def _snap_to(c, r):
    c = np.asarray(c, float)

    def fn(p):
        d = p - c
        return c + r * d / np.linalg.norm(d, axis=1, keepdims=True)

    return fn


@dataclass
class Bracket:
    """An L-shaped shelf bracket in millimetres, bolted through two holes in its upright and loaded at the tip
    of its arm. The inner corner is rounded with a fillet of the given radius."""

    domain: Domain
    hole_tags: list[int]
    load_tags: list[int]
    fillet: float


def bracket(fillet: float = 8.0, n_arc: int | None = None, n_hole: int = 28) -> Bracket:
    W, H, t = 120.0, 120.0, 24.0  # arm length, upright height, thickness of both legs
    if n_arc is None:
        n_arc = max(2, int(np.ceil(fillet * np.pi / 2 / 1.5)))  # pieces about 1.5 mm long
    pts = [[0, 0], [t, 0]]
    # Inner corner at (t, H - t), rounded towards the arm and upright.
    if fillet > 0:
        cx, cy = t + fillet, H - t - fillet
        ang = np.linspace(np.pi, np.pi / 2, n_arc + 1)
        arc = np.column_stack([cx + fillet * np.cos(ang), cy + fillet * np.sin(ang)])
        pts += arc.tolist()
    else:
        pts.append([t, H - t])
    pts += [[W, H - t], [W, H], [0, H]]
    outer = np.array(pts, float)
    nsides = len(outer)
    holes = [circle((t / 2, 22.0), 5.0, n_hole), circle((t / 2, H - t - 26.0), 5.0, n_hole)]
    # Side tags: the tip of the arm is the side from (W, H - t) to (W, H).
    tip = int(np.flatnonzero((np.abs(outer[:, 0] - W) < 1e-9) & (np.abs(outer[:, 1] - (H - t)) < 1e-9))[0])
    hole_tags = [list(range(nsides + k * n_hole, nsides + (k + 1) * n_hole)) for k in range(2)]
    snap = {}
    for k, (c, r) in enumerate([((t / 2, 22.0), 5.0), ((t / 2, H - t - 26.0), 5.0)]):
        for tag in hole_tags[k]:
            snap[tag] = _snap_to(c, r)
    if fillet > 0:
        cx, cy = t + fillet, H - t - fillet
        for tag in range(2, 2 + n_arc):
            snap[tag] = _snap_to((cx, cy), fillet)
    dom = Domain(outer, holes, snap)
    return Bracket(dom, hole_tags[0] + hole_tags[1], [tip], fillet)


def cantilever(L: float = 10.0, D: float = 1.0) -> Domain:
    """A rectangular beam [0, L] × [−D/2, D/2]; side 3 (x = 0) is the clamped end, side 1 (x = L) the tip."""
    return Domain(np.array([[0, -D / 2], [L, -D / 2], [L, D / 2], [0, D / 2]], float))

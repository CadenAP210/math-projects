"""Stretch goal: GJK and EPA, collision for any pair of convex shapes.

Everything works on the Minkowski difference D = A - B = {a - b}. The shapes overlap exactly
when D contains the origin, and their distance is the distance from the origin to D. D is
never built: all GJK and EPA need is its support function, the point furthest along a
direction d, which is s_A(d) - s_B(-d).

GJK (Gilbert-Johnson-Keerthi) walks a simplex of support points toward the origin, keeping
only the face, edge or vertex nearest to it, until the nearest point v stops improving
(v.v - v.w <= eps v.v for the new support point w = s_D(-v)). It ends with the distance
|v|, or with a tetrahedron around the origin.

EPA (expanding polytope) starts from that tetrahedron and grows a polytope inside D toward
its boundary, always expanding the face nearest the origin. When the support point along
that face's normal is no further out than the face, the face is on D's boundary: its
distance is the penetration depth and its normal the direction to push the shapes apart.

Spheres enter as a centre point plus a radius, so GJK and EPA only meet polyhedra and points
and stay exact. Barycentric weights on the final simplex or face give the witness points.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from rigid.body import Body, Box, Sphere
from rigid.convex import Convex

GJK_ITERATIONS = 64
EPA_ITERATIONS = 96
GJK_TOL = 1e-18  # squared distance treated as touching
DISTANCE_TOL = 1e-9  # metres


def cross(u, v) -> np.ndarray:
    """np.cross for two 3-vectors, without its ~20 us of argument handling (this is the hot path)."""
    return np.array((u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]))
EPA_TOL = 1e-9


@lru_cache(maxsize=None)
def _box_polytope(half: tuple) -> Convex:
    hx, hy, hz = half
    return Convex([(x, y, z) for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)], name="box")


def polytope(shape) -> Convex | None:
    if isinstance(shape, Convex):
        return shape
    if isinstance(shape, Box):
        return _box_polytope(tuple(float(h) for h in shape.half))
    return None


def core_radius(shape) -> float:
    return float(shape.radius) if isinstance(shape, Sphere) else 0.0


def support(body: Body, d) -> np.ndarray:
    """The point of the body's core furthest along world direction d."""
    shape = body.shape
    if isinstance(shape, Sphere):
        return body.position.copy()
    r = body.rotation()
    local = r.T @ d
    if isinstance(shape, Box):
        h = np.asarray(shape.half, dtype=float)
        return body.position + r @ np.where(local >= 0, h, -h)
    verts = shape.vertices
    return body.position + r @ verts[int(np.argmax(verts @ local))]


def _point(a: Body, b: Body, d):
    pa = support(a, d)
    pb = support(b, -d)
    return pa - pb, pa, pb


# Closest point of a simplex to the origin, as barycentric weights over its points.


def _segment(p0, p1):
    e = p1 - p0
    t = -(p0 @ e) / (e @ e) if e @ e > 0 else 0.0
    if t <= 0:
        return [(0, 1.0)]
    if t >= 1:
        return [(1, 1.0)]
    return [(0, 1 - t), (1, t)]


def _triangle(a, b, c):
    """Ericson, Real-Time Collision Detection 5.1.5, for the point at the origin."""
    ab, ac, ap = b - a, c - a, -a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0 and d2 <= 0:
        return [(0, 1.0)]
    bp = -b
    d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0 and d4 <= d3:
        return [(1, 1.0)]
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3)
        return [(0, 1 - v), (1, v)]
    cp = -c
    d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0 and d5 <= d6:
        return [(2, 1.0)]
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6)
        return [(0, 1 - w), (2, w)]
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return [(1, 1 - w), (2, w)]
    denom = 1.0 / (va + vb + vc)
    v, w = vb * denom, vc * denom
    return [(0, 1 - v - w), (1, v), (2, w)]


def _outside(p, a, b, c, d) -> bool:
    """Is p on the far side of plane abc from d?"""
    n = cross(b - a, c - a)
    return ((p - a) @ n) * ((d - a) @ n) < 0


def _closest(points):
    """Weights [(index, weight)] of the point of the simplex nearest the origin, or None if it contains it."""
    if len(points) == 1:
        return [(0, 1.0)]
    if len(points) == 2:
        return _segment(*points)
    if len(points) == 3:
        return _triangle(*points)
    origin = np.zeros(3)
    best, best_dist = None, np.inf
    for face, other in (((0, 1, 2), 3), ((0, 1, 3), 2), ((0, 2, 3), 1), ((1, 2, 3), 0)):
        if not _outside(origin, *(points[i] for i in face), points[other]):
            continue
        weights = [(face[i], w) for i, w in _triangle(*(points[i] for i in face))]
        v = sum(w * points[i] for i, w in weights)
        if v @ v < best_dist:
            best, best_dist = weights, v @ v
    return best  # None: the origin is inside every face, so inside the tetrahedron


def gjk(a: Body, b: Body):
    """Distance between the cores of a and b: (distance, pa, pb, simplex). distance 0 means they overlap."""
    d = b.position - a.position
    if d @ d < 1e-18:
        d = np.array([1.0, 0.0, 0.0])
    simplex = [_point(a, b, -d)]
    v = simplex[0][0]
    for _ in range(GJK_ITERATIONS):
        vv = v @ v
        if vv < GJK_TOL:
            return 0.0, None, None, simplex
        w = _point(a, b, -v)
        # |v| - distance <= (v.v - v.w) / |v|: stop once that bound is below DISTANCE_TOL.
        if vv - v @ w[0] <= DISTANCE_TOL * np.sqrt(vv) or any(float((w[0] - s[0]) @ (w[0] - s[0])) < 1e-28 for s in simplex):
            break  # no support point gets meaningfully closer: v is the nearest point of D
        trial = simplex + [w]
        weights = _closest([s[0] for s in trial])
        if weights is None:
            return 0.0, None, None, trial
        trial = [trial[i] for i, _ in weights]
        v_new = sum(wt * s[0] for (_, wt), s in zip(weights, trial))
        if v_new @ v_new >= vv:
            break  # rounding on a nearly flat simplex; the distance can only shrink, so keep the last
        simplex, v = trial, v_new
    weights = _closest([s[0] for s in simplex]) or [(i, 1.0 / len(simplex)) for i in range(len(simplex))]
    pa = sum(w * simplex[i][1] for i, w in weights)
    pb = sum(w * simplex[i][2] for i, w in weights)
    return float(np.linalg.norm(pa - pb)), pa, pb, simplex


def _full_tetrahedron(a: Body, b: Body, simplex):
    """Grow GJK's final simplex to a tetrahedron that is not flat, adding support points."""
    pts = list(simplex)
    axes = [np.array(x, dtype=float) for x in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
    if len(pts) == 1:
        for d in axes:
            p = _point(a, b, d)
            if np.linalg.norm(p[0] - pts[0][0]) > 1e-9:
                pts.append(p)
                break
    if len(pts) == 2:
        e = pts[1][0] - pts[0][0]
        for d in axes:
            n = cross(e, d)
            if n @ n > 1e-12:
                for s in (1, -1):
                    p = _point(a, b, s * n)
                    if np.linalg.norm(cross(e, p[0] - pts[0][0])) > 1e-9:
                        pts.append(p)
                        break
                if len(pts) == 3:
                    break
    if len(pts) == 3:
        n = cross(pts[1][0] - pts[0][0], pts[2][0] - pts[0][0])
        for s in (1, -1):
            p = _point(a, b, s * n)
            if abs((p[0] - pts[0][0]) @ n) > 1e-12:
                pts.append(p)
                break
    return pts if len(pts) == 4 else None


def epa(a: Body, b: Body, simplex):
    """Penetration of the cores: (depth, normal from a toward b, pa, pb)."""
    verts = _full_tetrahedron(a, b, simplex)
    if verts is None:
        return 0.0, None, None, None
    inside = sum(v[0] for v in verts) / 4.0
    faces = []

    def add(i, j, k):
        p0, p1, p2 = verts[i][0], verts[j][0], verts[k][0]
        n = cross(p1 - p0, p2 - p0)
        size = np.linalg.norm(n)
        if size < 1e-14:
            return
        n /= size
        if (p0 - inside) @ n < 0:  # orient outward, away from the polytope's interior
            j, k = k, j
            n = -n
        faces.append([i, j, k, n, float(n @ p0)])

    for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        add(*f)

    best = None
    for _ in range(EPA_ITERATIONS):
        best = min(faces, key=lambda f: f[4])
        n, dist = best[3], best[4]
        p = _point(a, b, n)
        if p[0] @ n - dist < EPA_TOL:
            break
        verts.append(p)
        new = len(verts) - 1
        visible = [f for f in faces if f[3] @ (p[0] - verts[f[0]][0]) > 1e-12]
        edges = {}
        for f in visible:
            for e in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                if (e[1], e[0]) in edges:
                    del edges[(e[1], e[0])]  # shared by two visible faces: interior to the hole
                else:
                    edges[e] = True
        faces = [f for f in faces if not any(f is g for g in visible)]
        for i, j in edges:
            p0, p1 = verts[i][0], verts[j][0]
            nn = cross(p1 - p0, p[0] - p0)
            size = np.linalg.norm(nn)
            if size < 1e-14:
                continue
            nn /= size
            faces.append([i, j, new, nn, float(nn @ p0)])
        if not faces:
            return 0.0, None, None, None
    i, j, k, n, dist = best
    # Barycentric coordinates of the origin's projection n * dist on the face give the witnesses.
    weights = _triangle(*(verts[x][0] - n * dist for x in (i, j, k)))
    idx = (i, j, k)
    pa = sum(w * verts[idx[m]][1] for m, w in weights)
    pb = sum(w * verts[idx[m]][2] for m, w in weights)
    return float(dist), n, pa, pb


def distance(a: Body, b: Body):
    """Gap between the shapes (negative inside) and the nearest points of each."""
    ra, rb = core_radius(a.shape), core_radius(b.shape)
    d, pa, pb, simplex = gjk(a, b)
    if d > 0:
        n = (pb - pa) / d
        return d - ra - rb, pa + ra * n, pb - rb * n
    depth, n, pa, pb = epa(a, b, simplex)
    if n is None:
        return -(ra + rb), a.position, b.position
    return -(depth + ra + rb), pa + ra * n, pb - rb * n


def penetration(a: Body, b: Body):
    """(depth, normal from a toward b, point on a, point on b) for overlapping shapes."""
    ra, rb = core_radius(a.shape), core_radius(b.shape)
    d, pa, pb, simplex = gjk(a, b)
    if d > 0:
        n = (pb - pa) / d
        return ra + rb - d, n, pa + ra * n, pb - rb * n
    depth, n, pa, pb = epa(a, b, simplex)
    return depth + ra + rb, n, pa + ra * n, pb - rb * n

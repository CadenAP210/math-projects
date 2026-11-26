"""A second route to the Delaunay triangulation: triangulate any old way, then flip edges (Lawson, 1977).

The sweep triangulation adds points left to right, joining each new point to every hull edge it can see. It is
valid but full of slivers. An interior edge is illegal when the vertex across it lies inside the circumcircle of
the triangle on this side; flipping it to the quadrilateral's other diagonal makes it legal, and the smallest of
the six angles involved goes up. Because each flip raises the sorted list of all angles, the process ends, and
it can only end at the triangulation with no illegal edges: the Delaunay one, which therefore maximizes the
minimum angle.
"""

from __future__ import annotations

import math

import numpy as np

from .predicates import Predicates


def sweep_triangulation(points, exact: bool = True) -> list[tuple[int, int, int]]:
    pts = np.asarray(points, dtype=float)
    pred = Predicates(pts[:, 0], pts[:, 1], exact=exact)
    order = sorted(range(len(pts)), key=lambda i: (pred.x[i], pred.y[i]))
    uniq = [order[0]] if order else []
    for i in order[1:]:
        j = uniq[-1]
        if pred.x[i] != pred.x[j] or pred.y[i] != pred.y[j]:
            uniq.append(i)
    # Leading collinear run: the first point off its line fans to all of it.
    k = 2
    while k < len(uniq) and pred.orient(uniq[0], uniq[1], uniq[k]) == 0:
        k += 1
    if k >= len(uniq):
        return []
    line, p = uniq[:k], uniq[k]
    if pred.orient(line[0], line[1], p) > 0:
        tris = [(line[i], line[i + 1], p) for i in range(k - 1)]
    else:
        tris = [(line[i + 1], line[i], p) for i in range(k - 1)]
    hull = _ccw(line + [p], pred)
    for p in uniq[k + 1:]:
        m = len(hull)
        visible = [pred.orient(hull[i], hull[(i + 1) % m], p) < 0 for i in range(m)]
        for i in range(m):
            if visible[i]:
                tris.append((hull[(i + 1) % m], hull[i], p))
        # New hull: drop vertices strictly between visible edges, insert p.
        start = next(i for i in range(m) if visible[i] and not visible[i - 1])
        end = start
        while visible[end % m]:
            end += 1
        keep = [hull[(end + j) % m] for j in range(m - (end - start) + 1)]
        hull = keep + [p]
    return tris


def _ccw(poly, pred):
    area2 = 0.0
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        area2 += pred.x[a] * pred.y[b] - pred.x[b] * pred.y[a]
    return poly if area2 > 0 else poly[::-1]


def angles(points, tri) -> list[float]:
    p = np.asarray(points, dtype=float)
    out = []
    for i in range(3):
        a, b, c = p[tri[i]], p[tri[(i + 1) % 3]], p[tri[(i + 2) % 3]]
        u, v = b - a, c - a
        out.append(math.degrees(math.atan2(abs(u[0] * v[1] - u[1] * v[0]), u @ v)))
    return out


def min_angle(points, tris) -> float:
    return min((min(angles(points, t)) for t in tris), default=180.0)


def lawson(points, tris, record: bool = False):
    """Flip illegal edges until none remain. Returns the triangles and, if asked, the flips made as
    (a, b, c, d): edge a–b replaced by c–d."""
    pts = np.asarray(points, dtype=float)
    pred = Predicates(pts[:, 0], pts[:, 1], exact=True)
    tris = [tuple(t) for t in tris]
    owner: dict[tuple[int, int], int] = {}
    for k, (a, b, c) in enumerate(tris):
        owner[(a, b)] = owner[(b, c)] = owner[(c, a)] = k
    stack = list(owner)
    flips = []

    def third(t, a, b):
        return next(v for v in tris[t] if v != a and v != b)

    while stack:
        a, b = stack.pop()
        t = owner.get((a, b))
        s = owner.get((b, a))
        if t is None or s is None:
            continue
        c, d = third(t, a, b), third(s, b, a)
        # Triangle t = (a, b, c) counterclockwise; d is across a→b.
        if pred.incircle(a, b, c, d) <= 0:
            continue
        for e in ((a, b), (b, c), (c, a), (b, a), (a, d), (d, b)):
            owner.pop(e, None)
        tris[t] = (a, d, c)
        tris[s] = (d, b, c)
        for k in (t, s):
            x, y, z = tris[k]
            owner[(x, y)] = owner[(y, z)] = owner[(z, x)] = k
        flips.append((a, b, c, d))
        stack.extend([(a, d), (d, b), (b, c), (c, a)])
    return (tris, flips) if record else tris

"""Step 1: rays against spheres, planes and triangles, for many rays at once.

Every function takes ray origins o and unit directions d as (N, 3) arrays and returns the
nearest hit distance t per ray (inf for a miss). A hit must lie beyond EPS, so a ray
leaving a surface doesn't hit the surface it left.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-6
CHUNK = 1 << 21  # ray-triangle pairs per batch, to bound memory


def intersect_spheres(o, d, centres, radii, tmax=None):
    """Nearest sphere per ray: solve |o + t d - c|^2 = r^2, a quadratic in t with a = 1.

    With b' = d . (o - c) and c' = |o - c|^2 - r^2, the roots are t = -b' -/+ sqrt(b'^2 - c').
    Take the near root if it is ahead of the ray, else the far one (the ray starts inside).
    """
    n = len(o)
    best = np.full(n, np.inf) if tmax is None else np.asarray(tmax, dtype=float).copy()
    idx = np.full(n, -1)
    for k in range(len(centres)):
        oc = o - centres[k]
        b = np.einsum("ij,ij->i", d, oc)
        c = np.einsum("ij,ij->i", oc, oc) - radii[k] ** 2
        disc = b * b - c
        hit = disc >= 0
        root = np.sqrt(np.where(hit, disc, 0.0))
        near = -b - root
        far = -b + root
        t = np.where(near > EPS, near, np.where(far > EPS, far, np.inf))
        t = np.where(hit, t, np.inf)
        closer = t < best
        best = np.where(closer, t, best)
        idx = np.where(closer, k, idx)
    if tmax is not None:
        best = np.where(idx >= 0, best, np.inf)
    return best, idx


def intersect_plane(o, d, normal, offset):
    """Plane n . x = offset: t = (offset - n . o) / (n . d), if the ray isn't parallel and t > EPS."""
    normal = np.asarray(normal, dtype=float)
    denom = d @ normal
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (offset - o @ normal) / denom
    return np.where((np.abs(denom) > 1e-12) & (t > EPS), t, np.inf)


def intersect_triangles(o, d, v0, e1, e2, tmax=None):
    """Nearest triangle per ray by Moller-Trumbore, brute force over every pair.

    Writing the hit as o + t d = v0 + u e1 + v e2 and solving the 3x3 system by Cramer's
    rule: with p = d x e2, det = e1 . p, s = o - v0, q = s x e1,
    u = s . p / det, v = d . q / det, t = e2 . q / det. Inside means u, v >= 0, u + v <= 1.
    Returns t, triangle index (-1 on a miss) and the barycentric u, v of the hit.
    """
    n, m = len(o), len(v0)
    best = np.full(n, np.inf) if tmax is None else np.asarray(tmax, dtype=float).copy()
    idx = np.full(n, -1)
    bu = np.zeros(n)
    bv = np.zeros(n)
    if m == 0 or n == 0:
        return np.where(idx >= 0, best, np.inf), idx, bu, bv
    step = max(1, CHUNK // m)
    for start in range(0, n, step):
        sl = slice(start, start + step)
        t, k, u, v = _mt_block(o[sl], d[sl], v0, e1, e2)
        closer = t < best[sl]
        best[sl] = np.where(closer, t, best[sl])
        idx[sl] = np.where(closer, k, idx[sl])
        bu[sl] = np.where(closer, u, bu[sl])
        bv[sl] = np.where(closer, v, bv[sl])
    return np.where(idx >= 0, best, np.inf), idx, bu, bv


def _mt_block(o, d, v0, e1, e2):
    """Moller-Trumbore for every ray in the block against every triangle; the nearest per ray."""
    p = np.cross(d[:, None, :], e2[None, :, :])
    det = np.einsum("tk,ntk->nt", e1, p)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o[:, None, :] - v0[None, :, :]
    u = np.einsum("ntk,ntk->nt", s, p) * inv
    q = np.cross(s, e1[None, :, :])
    v = np.einsum("nk,ntk->nt", d, q) * inv
    t = np.einsum("tk,ntk->nt", e2, q) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > EPS)
    t = np.where(hit, t, np.inf)
    k = np.argmin(t, axis=1)
    rows = np.arange(len(o))
    tk = t[rows, k]
    found = np.isfinite(tk)
    return tk, np.where(found, k, -1), u[rows, k], v[rows, k]


def triangle_normals(e1, e2):
    """Unit geometric normals e1 x e2: counter-clockwise vertices face the viewer."""
    n = np.cross(e1, e2)
    return n / np.linalg.norm(n, axis=1, keepdims=True)

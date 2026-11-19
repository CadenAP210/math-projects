"""The hot loop compiled: BVH traversal per ray with Numba, in parallel over rays.

Same answers as BVH._traverse, written the way a C++ tracer would: one ray at a time, a
fixed-size stack, the nearer child box visited first so the far one can often be skipped.
Only used where Numba exists (desktop renders); the browser uses the NumPy traversal.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from tracer.geometry import EPS

STACK = 64


@njit(cache=True, inline="always")
def _box(lo, hi, ox, oy, oz, ix, iy, iz, tmax):
    t1 = (lo[0] - ox) * ix
    t2 = (hi[0] - ox) * ix
    near = min(t1, t2)
    far = max(t1, t2)
    t1 = (lo[1] - oy) * iy
    t2 = (hi[1] - oy) * iy
    near = max(near, min(t1, t2))
    far = min(far, max(t1, t2))
    t1 = (lo[2] - oz) * iz
    t2 = (hi[2] - oz) * iz
    near = max(near, min(t1, t2))
    far = min(far, max(t1, t2))
    if near <= far and far > EPS and near < tmax:
        return near
    return np.inf


@njit(cache=True)
def _trace(lo, hi, left, right, first, count, v0, e1, e2, o, d, tmax, any_hit, out_t, out_k, out_u, out_v):
    for r in prange(o.shape[0]):
        ox, oy, oz = o[r, 0], o[r, 1], o[r, 2]
        dx, dy, dz = d[r, 0], d[r, 1], d[r, 2]
        ix = 1.0 / dx if dx != 0.0 else np.inf
        iy = 1.0 / dy if dy != 0.0 else np.inf
        iz = 1.0 / dz if dz != 0.0 else np.inf
        best = tmax[r]
        hit_k = -1
        hu = 0.0
        hv = 0.0
        stack = np.empty(STACK, dtype=np.int64)
        top = 0
        if _box(lo[0], hi[0], ox, oy, oz, ix, iy, iz, best) < np.inf:
            stack[0] = 0
            top = 1
        while top > 0:
            top -= 1
            node = stack[top]
            # Re-test: a nearer hit may have been found since this node was pushed.
            if _box(lo[node], hi[node], ox, oy, oz, ix, iy, iz, best) == np.inf:
                continue
            c = count[node]
            if c > 0:
                f = first[node]
                for k in range(f, f + c):
                    px = dy * e2[k, 2] - dz * e2[k, 1]
                    py = dz * e2[k, 0] - dx * e2[k, 2]
                    pz = dx * e2[k, 1] - dy * e2[k, 0]
                    det = e1[k, 0] * px + e1[k, 1] * py + e1[k, 2] * pz
                    if abs(det) < 1e-12:
                        continue
                    inv = 1.0 / det
                    sx, sy, sz = ox - v0[k, 0], oy - v0[k, 1], oz - v0[k, 2]
                    u = (sx * px + sy * py + sz * pz) * inv
                    if u < 0.0 or u > 1.0:
                        continue
                    qx = sy * e1[k, 2] - sz * e1[k, 1]
                    qy = sz * e1[k, 0] - sx * e1[k, 2]
                    qz = sx * e1[k, 1] - sy * e1[k, 0]
                    v = (dx * qx + dy * qy + dz * qz) * inv
                    if v < 0.0 or u + v > 1.0:
                        continue
                    t = (e2[k, 0] * qx + e2[k, 1] * qy + e2[k, 2] * qz) * inv
                    if t > EPS and t < best:
                        best = t
                        hit_k = k
                        hu = u
                        hv = v
                if any_hit and hit_k >= 0:
                    break
            else:
                a = left[node]
                b = right[node]
                ta = _box(lo[a], hi[a], ox, oy, oz, ix, iy, iz, best)
                tb = _box(lo[b], hi[b], ox, oy, oz, ix, iy, iz, best)
                if ta > tb:  # push the farther child first, so the nearer one is popped next
                    a, b = b, a
                    ta, tb = tb, ta
                if tb < np.inf:
                    stack[top] = b
                    top += 1
                if ta < np.inf:
                    stack[top] = a
                    top += 1
        out_k[r] = hit_k
        out_t[r] = best if hit_k >= 0 else np.inf
        out_u[r] = hu
        out_v[r] = hv


def _run(bvh, o, d, tmax, any_hit):
    n = len(o)
    o = np.ascontiguousarray(o, dtype=np.float64)
    d = np.ascontiguousarray(d, dtype=np.float64)
    limit = np.full(n, np.inf) if tmax is None else np.ascontiguousarray(tmax, dtype=np.float64)
    t = np.empty(n)
    k = np.empty(n, dtype=np.int64)
    u = np.empty(n)
    v = np.empty(n)
    _trace(bvh.lo, bvh.hi, bvh.left, bvh.right, bvh.first, bvh.count, bvh.tv0, bvh.te1, bvh.te2,
           o, d, limit, any_hit, t, k, u, v)
    return t, k, u, v


def intersect(bvh, o, d, tmax=None):
    return _run(bvh, o, d, tmax, False)


def occluded(bvh, o, d, tmax):
    return _run(bvh, o, d, tmax, True)[1] >= 0

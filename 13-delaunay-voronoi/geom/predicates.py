"""Orientation and in-circle predicates.

Every algorithm in this package makes its decisions through two signs:

    orient(a, b, c)    = sign det | bx − ax   by − ay |      > 0 when a, b, c turn left (counterclockwise)
                                  | cx − ax   cy − ay |

    incircle(a, b, c, d) = sign det | ax − dx   ay − dy   (ax − dx)² + (ay − dy)² |
                                    | bx − dx   by − dy   (bx − dx)² + (by − dy)² |     > 0 when d is inside the
                                    | cx − dx   cy − dy   (cx − dx)² + (cy − dy)² |       circle through a, b, c
                                                                                          (a, b, c counterclockwise)

The in-circle test is an orientation test one dimension up: lift each point onto the paraboloid z = x² + y²,
and d lies inside the circle exactly when its lifted point lies below the plane through the other three.

Three versions of each:

* `*_float` evaluates the determinant in floating point and returns its sign. Rounding can give the wrong sign,
  or zero, for nearly degenerate inputs.
* `*_exact` scales the coordinates by a common power of two into integers (every float is an integer over a
  power of two, so this is exact) and evaluates the same formula in Python's unbounded integers.
* `orient` and `incircle` are filtered: they evaluate in floating point together with a bound on the rounding
  error (Shewchuk's first-stage bounds), and fall back to the exact version only when the bound doesn't settle
  the sign. The answer is always the exact one; the cost is usually the float one.
"""

from __future__ import annotations

EPS = 2.0**-53  # half an ulp of 1.0: the relative error of one correctly rounded operation
ORIENT_BOUND = (3.0 + 16.0 * EPS) * EPS
INCIRCLE_BOUND = (10.0 + 96.0 * EPS) * EPS

# How often the filters needed exact arithmetic. Reset with `reset_stats()`.
stats = {"orient": 0, "orient_exact": 0, "incircle": 0, "incircle_exact": 0}


def reset_stats():
    for k in stats:
        stats[k] = 0


def _sign(x) -> int:
    return (x > 0) - (x < 0)


# ------------------------------------------------------------------------------------------------- orientation


def orient_float(ax, ay, bx, by, cx, cy) -> int:
    return _sign((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))


def _integers(values):
    """Scale floats by a common power of two so they all become integers, exactly. A float is an integer over a
    power of two, so this loses nothing, and integer arithmetic is much faster than Fraction's (no gcds)."""
    ratios = [float(v).as_integer_ratio() for v in values]
    den = max(d for _, d in ratios)
    return [n * (den // d) for n, d in ratios]


def orient_exact(ax, ay, bx, by, cx, cy) -> int:
    ax, ay, bx, by, cx, cy = _integers((ax, ay, bx, by, cx, cy))
    return _sign((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))


def orient(ax, ay, bx, by, cx, cy) -> int:
    stats["orient"] += 1
    left = (ax - cx) * (by - cy)
    right = (ay - cy) * (bx - cx)
    det = left - right
    bound = ORIENT_BOUND * (abs(left) + abs(right))
    if det > bound:
        return 1
    if -det > bound:
        return -1
    stats["orient_exact"] += 1
    return orient_exact(ax, ay, bx, by, cx, cy)


# ------------------------------------------------------------------------------------------------- in-circle


def _incircle_terms(ax, ay, bx, by, cx, cy, dx, dy):
    adx, ady = ax - dx, ay - dy
    bdx, bdy = bx - dx, by - dy
    cdx, cdy = cx - dx, cy - dy
    alift = adx * adx + ady * ady
    blift = bdx * bdx + bdy * bdy
    clift = cdx * cdx + cdy * cdy
    return adx, ady, bdx, bdy, cdx, cdy, alift, blift, clift


def incircle_float(ax, ay, bx, by, cx, cy, dx, dy) -> int:
    adx, ady, bdx, bdy, cdx, cdy, al, bl, cl = _incircle_terms(ax, ay, bx, by, cx, cy, dx, dy)
    return _sign(al * (bdx * cdy - cdx * bdy) + bl * (cdx * ady - adx * cdy) + cl * (adx * bdy - bdx * ady))


def incircle_exact(ax, ay, bx, by, cx, cy, dx, dy) -> int:
    v = _integers((ax, ay, bx, by, cx, cy, dx, dy))
    adx, ady, bdx, bdy, cdx, cdy, al, bl, cl = _incircle_terms(*v)
    return _sign(al * (bdx * cdy - cdx * bdy) + bl * (cdx * ady - adx * cdy) + cl * (adx * bdy - bdx * ady))


def incircle(ax, ay, bx, by, cx, cy, dx, dy) -> int:
    stats["incircle"] += 1
    adx, ady = ax - dx, ay - dy
    bdx, bdy = bx - dx, by - dy
    cdx, cdy = cx - dx, cy - dy
    bdxcdy, cdxbdy = bdx * cdy, cdx * bdy
    cdxady, adxcdy = cdx * ady, adx * cdy
    adxbdy, bdxady = adx * bdy, bdx * ady
    alift = adx * adx + ady * ady
    blift = bdx * bdx + bdy * bdy
    clift = cdx * cdx + cdy * cdy
    det = alift * (bdxcdy - cdxbdy) + blift * (cdxady - adxcdy) + clift * (adxbdy - bdxady)
    permanent = ((abs(bdxcdy) + abs(cdxbdy)) * alift + (abs(cdxady) + abs(adxcdy)) * blift
                 + (abs(adxbdy) + abs(bdxady)) * clift)
    bound = INCIRCLE_BOUND * permanent
    if det > bound:
        return 1
    if -det > bound:
        return -1
    stats["incircle_exact"] += 1
    return incircle_exact(ax, ay, bx, by, cx, cy, dx, dy)


# ------------------------------------------------------------------------------------------------- choosing


class Predicates:
    """A pair of predicates on point indices into an array, so algorithms can run with either arithmetic."""

    def __init__(self, xs, ys, exact: bool = True):
        self.x = [float(v) for v in xs]
        self.y = [float(v) for v in ys]
        self.exact = exact
        self._o = orient if exact else orient_float
        self._i = incircle if exact else incircle_float

    def orient(self, a: int, b: int, c: int) -> int:
        x, y = self.x, self.y
        return self._o(x[a], y[a], x[b], y[b], x[c], y[c])

    def incircle(self, a: int, b: int, c: int, d: int) -> int:
        x, y = self.x, self.y
        return self._i(x[a], y[a], x[b], y[b], x[c], y[c], x[d], y[d])


def kettner_grid(size: int = 256, exact: bool = False, q=(12.0, 12.0), r=(24.0, 24.0), base=(0.5, 0.5)):
    """The orientation of p = base + (i, j)·ulp against the line through q and r, for a size × size grid of p.

    This is the picture from Kettner, Mehlhorn, Pion, Schirra and Yap, "Classroom examples of robustness problems
    in geometric computations" (2008). Exactly, the line y = x splits the grid along its diagonal. In floating
    point the answer comes out as a scatter of wrong signs near the line.
    """
    import numpy as np

    u = 2.0**-53
    out = np.zeros((size, size), dtype=np.int8)
    f = orient_exact if exact else orient_float
    for j in range(size):
        py = base[1] + j * u
        for i in range(size):
            out[j, i] = f(base[0] + i * u, py, q[0], q[1], r[0], r[1])
    return out

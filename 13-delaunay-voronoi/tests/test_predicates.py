from fractions import Fraction

import numpy as np
import pytest

from geom import predicates as P

U = 2.0**-53


def det3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def near_degenerate(rng, k):
    """Points within a few ulps of a line, or rounded onto a circle: where floating point goes wrong."""
    if k % 2:
        t = 0.5 + rng.integers(0, 64, size=4) * U * 4
        return np.c_[t, t + rng.integers(-2, 3, size=4) * U].ravel()
    th = rng.random(4) * 2 * np.pi
    return (np.c_[np.cos(th), np.sin(th)] * rng.choice([1.0, 1e-8, 1e8]) + rng.random(2)).ravel()


def test_orient_signs_on_a_simple_triangle():
    assert P.orient(0, 0, 1, 0, 0, 1) == 1
    assert P.orient(0, 0, 0, 1, 1, 0) == -1
    assert P.orient(0, 0, 1, 1, 2, 2) == 0


def test_incircle_signs():
    assert P.incircle(1, 0, 0, 1, -1, 0, 0, 0) == 1
    assert P.incircle(1, 0, 0, 1, -1, 0, 0, -1) == 0
    assert P.incircle(1, 0, 0, 1, -1, 0, 3, 3) == -1


def test_filtered_predicates_always_agree_with_exact():
    rng = np.random.default_rng(0)
    for k in range(3000):
        v = near_degenerate(rng, k) if k % 3 else rng.random(8)
        assert P.orient(*v[:6]) == P.orient_exact(*v[:6])
        assert P.incircle(*v) == P.incircle_exact(*v)


def test_float_predicates_do_fail_on_near_degenerate_input():
    grid_f, grid_e = P.kettner_grid(64), P.kettner_grid(64, exact=True)
    assert (grid_f != grid_e).sum() > 100
    assert ((grid_f * grid_e) < 0).sum() > 0  # some answers have the opposite sign, not just a false zero


def test_kettner_grid_is_clean_when_exact():
    g = P.kettner_grid(64, exact=True)
    i, j = np.meshgrid(np.arange(64), np.arange(64))
    assert (g == np.sign(j - i)).all()  # left of y = x above the diagonal, collinear on it


def test_incircle_is_orientation_of_the_lifted_points():
    rng = np.random.default_rng(2)
    for _ in range(500):
        pts = [tuple(Fraction(float(c)) for c in rng.integers(-5, 6, 2)) for _ in range(4)]
        (ax, ay), (bx, by), (cx, cy), (dx, dy) = pts
        lift = lambda x, y: x * x + y * y  # noqa: E731
        # Below the plane through the lifted a, b, c (counterclockwise) ⇔ inside the circle.
        m = [[ax - dx, ay - dy, lift(ax, ay) - lift(dx, dy)], [bx - dx, by - dy, lift(bx, by) - lift(dx, dy)],
             [cx - dx, cy - dy, lift(cx, cy) - lift(dx, dy)]]
        s = (det3(m) > 0) - (det3(m) < 0)
        assert P.incircle(*map(float, (ax, ay, bx, by, cx, cy, dx, dy))) == s


def test_symmetries():
    rng = np.random.default_rng(3)
    for _ in range(300):
        a, b, c, d = (tuple(rng.integers(-3, 4, 2).astype(float)) for _ in range(4))
        assert P.orient(*a, *b, *c) == P.orient(*b, *c, *a) == -P.orient(*b, *a, *c)
        assert P.incircle(*a, *b, *c, *d) == P.incircle(*b, *c, *a, *d) == -P.incircle(*b, *a, *c, *d)


def test_filter_rarely_needs_exact_arithmetic_on_random_input():
    P.reset_stats()
    rng = np.random.default_rng(4)
    for _ in range(2000):
        P.incircle(*rng.random(8))
    assert P.stats["incircle_exact"] <= 2


@pytest.mark.parametrize("scale", [1e-300, 1e-20, 1.0, 1e20, 1e150])
def test_exact_at_extreme_scales(scale):
    v = np.array([0.0, 0.0, 1.0, 1.0, 2.0, 2.0 + 2**-40]) * scale
    assert P.orient(*v) == P.orient_exact(*v) == 1

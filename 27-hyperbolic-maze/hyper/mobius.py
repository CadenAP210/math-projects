"""Orientation-preserving isometries of the Poincaré disk.

Every one is a Möbius map z -> (a z + b) / (conj(b) z + conj(a)) with |a|^2 - |b|^2 = 1, the group SU(1,1).
A map is stored as the pair (a, b). Composition is the 2x2 matrix product, which keeps that form, so there
is no division and no loss of precision near the edge of the disk until a point is actually evaluated.
Arrays of a and b work everywhere a single map does.
"""

from __future__ import annotations

import numpy as np

I = (1 + 0j, 0j)


def compose(m1, m2):
    """m1 after m2."""
    a1, b1 = m1
    a2, b2 = m2
    return a1 * a2 + b1 * np.conj(b2), a1 * b2 + b1 * np.conj(a2)


def inverse(m):
    a, b = m
    return np.conj(a), -b


def apply(m, z):
    a, b = m
    return (a * z + b) / (np.conj(b) * z + np.conj(a))


def det(m):
    a, b = m
    return np.abs(a) ** 2 - np.abs(b) ** 2


def normalize(m):
    """Project back onto |a|^2 - |b|^2 = 1 after rounding has crept in."""
    s = np.sqrt(det(m))
    return m[0] / s, m[1] / s


def rotation(theta):
    """Rotation by theta about the centre of the disk."""
    return np.exp(0.5j * theta), 0j


def translation(d, direction=0.0):
    """Slide a hyperbolic distance d along the diameter at angle `direction`; 0 goes to tanh(d/2) e^{i direction}."""
    return np.cosh(d / 2) + 0j, np.sinh(d / 2) * np.exp(1j * direction)


def moving(z):
    """The translation taking 0 to z."""
    z = complex(z)
    s = np.sqrt(1 - abs(z) ** 2)
    return 1 / s + 0j, z / s


def origin_image(m):
    """Where the map sends 0."""
    a, b = m
    return b / np.conj(a)


def hyperboloid(m):
    """The image of 0 as a point (x, y, t) on the hyperboloid t^2 - x^2 - y^2 = 1.

    Read straight off the matrix: no 1 - |z|^2 cancellation, so it stays accurate for points far from 0."""
    a, b = m
    w = 2 * a * b
    return np.real(w), np.imag(w), np.abs(a) ** 2 + np.abs(b) ** 2


def rotation_angle(m):
    """For a map that fixes 0 (b = 0), the angle it turns by, in [0, 2pi)."""
    return np.mod(2 * np.angle(m[0]), 2 * np.pi)


# ---- distances, angles, areas ----

def distance(z, w):
    return 2 * np.arctanh(np.abs(z - w) / np.abs(1 - np.conj(w) * z))


def distance_from_origin(m):
    """Distance from 0 to m(0), from the matrix: cosh d = |a|^2 + |b|^2."""
    a, b = m
    return np.arccosh(np.maximum(np.abs(a) ** 2 + np.abs(b) ** 2, 1.0))


def angle_at(z, w1, w2):
    """The interior angle at z between the geodesics to w1 and w2, in [0, pi]."""
    t = moving(-z)
    u1, u2 = apply(t, w1), apply(t, w2)
    return abs(np.angle(u2 / u1))


def triangle_area(z1, z2, z3):
    """Gauss–Bonnet: a geodesic triangle has area pi minus its angle sum."""
    return np.pi - angle_at(z1, z2, z3) - angle_at(z2, z3, z1) - angle_at(z3, z1, z2)


def to_klein(z):
    """Beltrami–Klein model: same disk, geodesics become straight chords."""
    return 2 * z / (1 + np.abs(z) ** 2)


def from_klein(k):
    return k / (1 + np.sqrt(np.maximum(1 - np.abs(k) ** 2, 0)))


def to_halfplane(z):
    """Upper half-plane model by the Cayley map; 0 goes to i and the point 1 to infinity."""
    return 1j * (1 + z) / (1 - z)


def _graded_rule(n=12, levels=48):
    """Gauss–Legendre panels on [0, 1], shrinking geometrically towards both ends. A corner near the edge of
    the disk makes the integrand spike at a wedge's end, and fixed Gauss points would miss the spike."""
    x, w = np.polynomial.legendre.leggauss(n)
    cuts = np.concatenate([[0.0], 0.5 * 0.5 ** np.arange(levels, 0, -1), [0.5]])
    cuts = np.unique(np.concatenate([cuts, 1 - cuts]))
    xs, ws = [], []
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        xs.append(lo + (x + 1) / 2 * (hi - lo))
        ws.append(w * (hi - lo) / 2)
    return np.concatenate(xs), np.concatenate(ws)


def polygon_area(vertices):
    """Hyperbolic area of a convex geodesic polygon that contains 0, by direct integration.

    In the Klein model the sides are straight and the area element is dx dy / (1 - r^2)^(3/2). Integrating
    over r from 0 to the side at each angle gives 1/sqrt(1 - rho^2) - 1, and Gauss–Legendre handles the
    angle on each side's wedge. This uses no angle sums, so it checks Gauss–Bonnet independently."""
    k = to_klein(np.asarray(vertices, dtype=complex))
    x, w = _graded_rule()
    total = 0.0
    for p0, p1 in zip(k, np.roll(k, -1)):
        th0, th1 = np.angle(p0), np.angle(p1)
        dth = np.mod(th1 - th0, 2 * np.pi)
        th = th0 + x * dth
        # where the ray at angle th meets the chord p0 -> p1
        d = p1 - p0
        u = np.exp(1j * th)
        s = np.imag(np.conj(d) * p0) / np.imag(np.conj(d) * u)
        rho = np.abs(s)
        total += np.sum(w * (1 / np.sqrt(1 - rho ** 2) - 1)) * dth
    return total


def geodesic_circle(z1, z2, eps=1e-12):
    """The circle carrying the geodesic through z1 and z2: (centre, radius), or None when it is a diameter.

    It passes through z1, z2 and the inverse point 1/conj(z1), so it meets the unit circle at right angles."""
    cross = np.imag(np.conj(z1) * z2)
    if abs(cross) < eps:
        return None
    # centre c with |c|^2 = r^2 + 1 (orthogonality) and |c - z|^2 = r^2 for z = z1, z2:
    # 2 Re(conj(c) z) = |z|^2 + 1, two linear equations in Re c, Im c
    A = np.array([[z1.real, z1.imag], [z2.real, z2.imag]]) * 2
    rhs = np.array([abs(z1) ** 2 + 1, abs(z2) ** 2 + 1])
    cx, cy = np.linalg.solve(A, rhs)
    c = complex(cx, cy)
    return c, np.sqrt(abs(c) ** 2 - 1)


def geodesic_points(z1, z2, n=32):
    """Points along the geodesic segment from z1 to z2."""
    t = moving(z1)
    w = apply(inverse(t), z2)  # z1 -> 0, so the segment is a straight radius to w
    d = distance(0, w)
    s = np.linspace(0, 1, n)
    return apply(t, np.tanh(s * d / 2) * np.exp(1j * np.angle(w)))

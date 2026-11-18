"""Step 5: joints as equality constraints, solved in the same Gauss-Seidel sweep as contacts.

Each joint reports rows (n, rA x n, rB x n, error): a Jacobian and the current position
error C. The solver asks for J v = -beta/dt C, which removes a fraction of the error per
step, and never clamps the impulse, since a joint can both push and pull.
"""

from __future__ import annotations

import numpy as np

from rigid import quat
from rigid.body import Body

ZERO = (0.0, 0.0, 0.0)


def _cross(a, b):
    return tuple(float(x) for x in np.cross(a, b))


def _perpendicular(axis):
    axis = np.asarray(axis, dtype=float)
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    b = np.cross(axis, helper)
    b /= np.linalg.norm(b)
    return b, np.cross(axis, b)


class Joint:
    def __init__(self, a: Body, b: Body):
        self.a, self.b = a, b
        self.impulses: list[float] = []  # last step's totals, for warm starting

    def _anchors(self, local_a, local_b):
        pa = self.a.position + quat.rotate(self.a.orientation, local_a)
        pb = self.b.position + quat.rotate(self.b.orientation, local_b)
        return pa, pb


class DistanceJoint(Joint):
    """Keeps |pB - pA| = length between two anchor points. C = |d| - L, J along d / |d|."""

    def __init__(self, a: Body, b: Body, length: float | None = None, anchor_a=ZERO, anchor_b=ZERO):
        super().__init__(a, b)
        self.local_a = np.asarray(anchor_a, dtype=float)
        self.local_b = np.asarray(anchor_b, dtype=float)
        pa, pb = self._anchors(self.local_a, self.local_b)
        self.length = float(np.linalg.norm(pb - pa)) if length is None else float(length)

    def anchors(self):
        return self._anchors(self.local_a, self.local_b)

    def rows(self):
        pa, pb = self.anchors()
        d = pb - pa
        dist = float(np.linalg.norm(d))
        if dist < 1e-9:
            return []
        n = d / dist
        ra, rb = pa - self.a.position, pb - self.b.position
        return [(tuple(n), _cross(ra, n), _cross(rb, n), dist - self.length)]


class HingeJoint(Joint):
    """A shared pivot point plus a shared axis: one rotational degree of freedom left.

    Point: three rows along x, y, z with C = (pB - pA)_k. Axis: with a1 the hinge axis on A
    and a2 on B, keep a2 . b1 = 0 and a2 . c1 = 0 for b1, c1 perpendicular to a1.
    Differentiating, d/dt (a2 . b1) = (wB x a2) . b1 + a2 . (wA x b1) = (wB - wA) . (a2 x b1),
    so that row is J = (0, -u, 0, u) with u = a2 x b1.
    """

    def __init__(self, a: Body, b: Body, point, axis):
        super().__init__(a, b)
        point = np.asarray(point, dtype=float)
        axis = np.asarray(axis, dtype=float)
        axis = axis / np.linalg.norm(axis)
        to_a, to_b = quat.conjugate(a.orientation), quat.conjugate(b.orientation)
        self.local_a = quat.rotate(to_a, point - a.position)
        self.local_b = quat.rotate(to_b, point - b.position)
        self.axis_a = quat.rotate(to_a, axis)
        self.axis_b = quat.rotate(to_b, axis)
        perp_b, perp_c = _perpendicular(axis)
        self.perp_a = (quat.rotate(to_a, perp_b), quat.rotate(to_a, perp_c))

    def anchors(self):
        return self._anchors(self.local_a, self.local_b)

    def rows(self):
        pa, pb = self.anchors()
        ra, rb = pa - self.a.position, pb - self.b.position
        out = []
        for k in range(3):
            n = np.zeros(3)
            n[k] = 1.0
            out.append((tuple(n), _cross(ra, n), _cross(rb, n), float(pb[k] - pa[k])))
        a2 = quat.rotate(self.b.orientation, self.axis_b)
        for perp in self.perp_a:
            p = quat.rotate(self.a.orientation, perp)
            u = _cross(a2, p)
            out.append((ZERO, u, u, float(a2 @ p)))
        return out

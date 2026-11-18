"""Step 4: contacts solved with sequential impulses (projected Gauss-Seidel), with friction.

Deriving the impulse. A contact between bodies A and B at world point p, with normal n
from A to B, must not approach: the relative normal velocity

    vn = n . (vB + wB x rB - vA - wA x rA),   rA = p - xA, rB = p - xB

must satisfy vn >= 0. Written as J v >= 0, with v = (vA, wA, vB, wB), the Jacobian is
J = (-n, -(rA x n), n, rB x n). An impulse along the constraint, P = J^T lambda, changes the
velocities by M^-1 J^T lambda, so after it vn' = vn + (J M^-1 J^T) lambda. Asking for
vn' = b (a target velocity) gives

    lambda = (b - vn) / k,   k = J M^-1 J^T = 1/mA + 1/mB + (IA^-1 (rA x n)) x rA . n
                                                       + (IB^-1 (rB x n)) x rB . n.

A contact can push but never pull, so the total impulse it has applied this step is
clamped to >= 0 (not each increment: an iteration may take back part of an earlier push).
Friction is the same with a tangent t in place of n and b = 0, its total clamped to
|lambda_t| <= mu lambda_n. Gauss-Seidel sweeps the contacts repeatedly, each using the
velocities the previous ones left, and converges to the coupled solution.

Two things keep stacks still (Catto's sequential-impulse talks):
- warm starting: each contact starts from last step's total impulse. Contacts are matched
  by position in both bodies' frames, not by feature id: when two equal boxes stack, their
  corners sit exactly on the clipping planes and the feature ids flicker with rounding;
- a penetration slop: only overlap beyond a few millimetres feeds the position bias
  b = beta/dt (depth - slop), so resting contacts aren't pushed apart every step;
- a relax pass (as in Box2D v3): positions move with the biased velocities, then a few
  more sweeps without the position bias remove the push from the velocities that are
  kept. Without it the push survives as real motion and a tall stack slowly rocks.
"""

from __future__ import annotations

from math import sqrt

import numpy as np

from rigid.body import Body, Box, Sphere
from rigid.collision import Contact, collide

BETA = 0.2  # fraction of the excess penetration removed per step
SLOP = 0.005  # metres of overlap tolerated without correction
BOUNCE_THRESHOLD = 0.5  # m/s: slower impacts don't bounce, so resting contacts stay put
RELAX_ITERATIONS = 4
MATCH_DISTANCE = 0.02
MARGIN = 0.02  # metres: report contacts this far apart as speculative  # metres: a contact inherits last step's impulse from one this close


def _cross(a, b):
    return (float(a[1] * b[2] - a[2] * b[1]), float(a[2] * b[0] - a[0] * b[2]), float(a[0] * b[1] - a[1] * b[0]))


def _matvec(m, v):
    """m is a 3x3 nested tuple; plain floats beat numpy at this size."""
    return (m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _tangents(n):
    """Two unit vectors perpendicular to n and to each other."""
    if abs(n[0]) > 0.57735:
        t = np.array([n[1], -n[0], 0.0])
    else:
        t = np.array([0.0, n[2], -n[1]])
    t /= np.linalg.norm(t)
    return t, np.array(_cross(n, t))


def bounding_radius(body: Body) -> float:
    shape = body.shape
    if isinstance(shape, Sphere):
        return shape.radius
    if isinstance(shape, Box):
        return float(np.linalg.norm(shape.half))
    return float(shape.radius)  # Convex: its furthest vertex from the centre of mass


CONTACT = -1  # parent code: total impulse clamped to >= 0
EQUALITY = -2  # parent code: joints, unclamped


def _row(ia, ib, n, ra, rb, inv_ia, inv_ib, inv_ma, inv_mb, parent=CONTACT, mu=0.0):
    """A row whose Jacobian is (-n, -(rA x n), n, rB x n): a contact normal, friction, or point joint."""
    return jacobian_row(ia, ib, n, _cross(ra, n), _cross(rb, n), inv_ia, inv_ib, inv_ma, inv_mb, parent, mu)


def jacobian_row(ia, ib, n, ran, rbn, inv_ia, inv_ib, inv_ma, inv_mb, parent=EQUALITY, mu=0.0):
    """One constraint row as a flat tuple of floats, for the Jacobian J = (-n, -ran, n, rbn).

    Holds J, the velocity change per unit impulse for each body (n/m and I^-1 ran), the
    effective mass 1/(J M^-1 J^T), and for friction the index of its normal row. Angular
    joint rows pass n = 0 and the same axis for ran and rbn.
    """
    aa = _matvec(inv_ia, ran)
    ab = _matvec(inv_ib, rbn)
    k = (inv_ma + inv_mb) * _dot(n, n) + _dot(aa, ran) + _dot(ab, rbn)
    mass = 1.0 / k if k > 0 else 0.0
    nx, ny, nz = (float(x) for x in n)
    return (ia, ib, nx, ny, nz, *ran, *rbn, inv_ma * nx, inv_ma * ny, inv_ma * nz,
            inv_mb * nx, inv_mb * ny, inv_mb * nz, *aa, *ab, mass, parent, mu)


class World:
    def __init__(self, gravity=(0.0, -9.81, 0.0), dt: float = 1 / 120, iterations: int = 12,
                 warm_start: bool = True):
        self.gravity = np.asarray(gravity, dtype=float)
        self.dt = dt
        self.iterations = iterations
        self.warm_start = warm_start
        self.bodies: list[Body] = []
        self.joints: list = []
        self.contacts: list[Contact] = []
        self.contacts_seen = 0
        self.time = 0.0
        self._previous: dict = {}
        self._joint_spans: list = []
        self._connected: set = set()

    def add(self, body: Body) -> Body:
        self.bodies.append(body)
        return body

    def remove(self, body: Body) -> None:
        self.bodies.remove(body)
        self.joints = [j for j in self.joints if body is not j.a and body is not j.b]
        self._connected = {frozenset((id(j.a), id(j.b))) for j in self.joints}

    def add_joint(self, joint):
        """Jointed bodies don't collide with each other: the joint decides how they meet."""
        self.joints.append(joint)
        self._connected.add(frozenset((id(joint.a), id(joint.b))))
        return joint

    def find_contacts(self) -> list[Contact]:
        out = []
        bodies = self.bodies
        radii = [bounding_radius(b) for b in bodies]
        for i in range(len(bodies)):
            a = bodies[i]
            for j in range(i + 1, len(bodies)):
                b = bodies[j]
                if (a.static and b.static) or frozenset((id(a), id(b))) in self._connected:
                    continue
                d = b.position - a.position
                reach = radii[i] + radii[j] + MARGIN
                if d @ d > reach * reach:
                    continue
                out.extend(collide(a, b, MARGIN))
        return out

    def step(self) -> None:
        dt = self.dt
        for body in self.bodies:
            body.integrate_velocity(dt, self.gravity)
        self.contacts = self.find_contacts()
        self.contacts_seen += len(self.contacts)
        (rows, relax_bias, total), vel = self._solve(self.contacts, dt)
        self._store(vel)
        for body in self.bodies:
            body.integrate_position(dt)
        if rows:
            self._sweep(rows, relax_bias, total, vel, RELAX_ITERATIONS)
            self._store(vel)
        for joint, start, count in self._joint_spans:
            joint.impulses = total[start:start + count]
        self.time += dt

    def _store(self, vel) -> None:
        for body, v in zip(self.bodies, vel):
            if not body.static:
                body.velocity = np.array(v[:3])
                body.angular_velocity = np.array(v[3:])

    @staticmethod
    def _sweep(rows, bias, total, vel, iterations: int) -> None:
        """Projected Gauss-Seidel over the rows, written out in floats: this loop is the hot path."""
        for _ in range(iterations):
            for i, row in enumerate(rows):
                (ia, ib, nx, ny, nz, ax, ay, az, bx, by, bz, lax, lay, laz, lbx, lby, lbz,
                 aax, aay, aaz, abx, aby, abz, mass, parent, mu) = row
                va = vel[ia]
                vb = vel[ib]
                vn = (vb[0] * nx + vb[1] * ny + vb[2] * nz + vb[3] * bx + vb[4] * by + vb[5] * bz
                      - va[0] * nx - va[1] * ny - va[2] * nz - va[3] * ax - va[4] * ay - va[5] * az)
                old = total[i]
                new = old + mass * (bias[i] - vn)
                if parent == -1:
                    if new < 0.0:
                        new = 0.0
                elif parent >= 0:
                    limit = mu * total[parent]
                    if new > limit:
                        new = limit
                    elif new < -limit:
                        new = -limit
                if new != old:
                    total[i] = new
                    p = new - old
                    va[0] -= lax * p
                    va[1] -= lay * p
                    va[2] -= laz * p
                    va[3] -= aax * p
                    va[4] -= aay * p
                    va[5] -= aaz * p
                    vb[0] += lbx * p
                    vb[1] += lby * p
                    vb[2] += lbz * p
                    vb[3] += abx * p
                    vb[4] += aby * p
                    vb[5] += abz * p

    def _match(self, key, local_a, local_b):
        old = self._previous.get(key)
        if not old:
            return (0.0, 0.0, 0.0)
        i = _nearest(old, local_a, local_b)
        if i is None:
            return (0.0, 0.0, 0.0)
        return old.pop(i)[2]  # each old contact warms at most one new one

    def _solve(self, contacts: list[Contact], dt: float):
        index = {id(b): i for i, b in enumerate(self.bodies)}
        # Velocities as flat float lists: [vx, vy, vz, wx, wy, wz] per body.
        vel = [[float(x) for x in b.velocity] + [float(x) for x in b.angular_velocity] for b in self.bodies]
        inv_m = [b.inv_mass for b in self.bodies]
        inv_i = [tuple(tuple(float(x) for x in r) for r in b.inv_inertia_world()) for b in self.bodies]
        rot = [b.rotation() for b in self.bodies]

        rows, bias, relax_bias, total, groups = [], [], [], [], []
        for c in contacts:
            ia, ib = index[id(c.a)], index[id(c.b)]
            key = (id(c.a), id(c.b))
            ra = c.point - c.a.position
            rb = c.point - c.b.position
            local_a = rot[ia].T @ ra
            local_b = rot[ib].T @ rb
            old = self._match(key, local_a, local_b) if self.warm_start else (0.0, 0.0, 0.0)
            n = c.normal
            va, vb = vel[ia], vel[ib]
            wa, wb = _cross(va[3:], ra), _cross(vb[3:], rb)
            vn = sum((vb[k] + wb[k] - va[k] - wa[k]) * n[k] for k in range(3))
            e = max(c.a.restitution, c.b.restitution)
            if c.depth < 0:
                # Speculative: the gap may close this step but not overfill, vn >= -gap / dt.
                target = keep = c.depth / dt
            else:
                target = BETA / dt * max(0.0, c.depth - SLOP)
                keep = 0.0
            # Bounce only if the contact actually closes during this step. (Not max(bounce, target)
            # unconditionally: "no bounce" is 0, which would override a speculative contact's
            # negative bound and glue bodies together across the gap.)
            if vn < -BOUNCE_THRESHOLD and vn * dt <= c.depth:
                bounce = -e * vn
                if c.depth < 0:
                    # The gap closes partway through the step, at tau = gap / |vn|. Moving the
                    # bodies at the bounce speed for the whole step would reverse them up to one
                    # step's travel short of touching, an error that accumulates in a Newton's
                    # cradle. Instead the position pass uses the step's true average: close the
                    # gap, then separate at e|vn| for the rest. The kept velocity is the bounce.
                    tau = c.depth / vn
                    target = (c.depth + bounce * (dt - tau)) / dt
                else:
                    target = max(target, bounce)
                keep = bounce
            mu = sqrt(c.a.friction * c.b.friction)
            t1, t2 = _tangents(n)
            # Friction rows first, then the normal, so the normal has the last word on penetration.
            base = len(rows)
            normal_at = base + 2
            args = (ra, rb, inv_i[ia], inv_i[ib], inv_m[ia], inv_m[ib])
            rows.append(_row(ia, ib, t1, *args, parent=normal_at, mu=mu))
            rows.append(_row(ia, ib, t2, *args, parent=normal_at, mu=mu))
            rows.append(_row(ia, ib, n, *args))
            bias.extend((0.0, 0.0, target))
            relax_bias.extend((0.0, 0.0, keep))
            total.extend((old[1], old[2], old[0]))
            groups.append((key, local_a, local_b, base))

        joint_spans = []
        for joint in self.joints:
            ia, ib = index[id(joint.a)], index[id(joint.b)]
            start = len(rows)
            for n, ran, rbn, error in joint.rows():
                rows.append(jacobian_row(ia, ib, n, ran, rbn, inv_i[ia], inv_i[ib], inv_m[ia], inv_m[ib]))
                bias.append(-BETA / dt * error)  # drive the position error back to zero
                relax_bias.append(0.0)
            count = len(rows) - start
            warm = joint.impulses if (self.warm_start and len(joint.impulses) == count) else [0.0] * count
            total.extend(warm)
            joint_spans.append((joint, start, count))

        if self.warm_start:
            for row, p in zip(rows, total):
                if p:
                    _apply(row, p, vel)

        self._sweep(rows, bias, total, vel, self.iterations)

        remembered: dict = {}
        for key, local_a, local_b, base in groups:
            remembered.setdefault(key, []).append((local_a, local_b, (total[base + 2], total[base], total[base + 1])))
        self._previous = remembered
        self._joint_spans = joint_spans
        return (rows, relax_bias, total), vel


def _nearest(old, local_a, local_b):
    best, best_d = None, MATCH_DISTANCE * MATCH_DISTANCE
    for i, (pa, pb, _) in enumerate(old):
        d = max(float((pa - local_a) @ (pa - local_a)), float((pb - local_b) @ (pb - local_b)))
        if d < best_d:
            best, best_d = i, d
    return best


def _apply(row, p: float, vel) -> None:
    """P = J^T p: -P on A at rA, +P on B at rB."""
    ia, ib = row[0], row[1]
    la, lb, aa, ab = row[11:14], row[14:17], row[17:20], row[20:23]
    va, vb = vel[ia], vel[ib]
    for k in range(3):
        va[k] -= la[k] * p
        vb[k] += lb[k] * p
        va[3 + k] -= aa[k] * p
        vb[3 + k] += ab[k] * p

"""Lattice Boltzmann: the D2Q9 lattice with BGK collisions.

Everything is in lattice units: one node is one length unit, one step is one time unit, and the sound speed is
cs = 1/√3. A distribution f[i, y, x] holds the share of fluid at node (x, y) moving with velocity c_i. Each step
relaxes f toward the local Maxwell–Boltzmann equilibrium with time constant τ, then moves every population one
node along its velocity. Chapman–Enskog expansion turns this into the Navier–Stokes equations with kinematic
viscosity ν = cs² (τ − ½) = (τ − ½)/3, up to errors of order Ma² and Δx².

Walls use halfway bounce-back: a population that would stream into a solid node comes back to the node it left,
reversed, one step later. That puts the wall halfway between the last fluid node and the first solid one. A wall
that moves (the cavity lid) adds momentum to the reflected populations.
"""

from __future__ import annotations

import numpy as np

C = np.array([(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)])
CX = C[:, 0].astype(float)
CY = C[:, 1].astype(float)
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])
CS2 = 1 / 3


def tau_for(nu):
    return 3 * nu + 0.5


def nu_for(tau):
    return (tau - 0.5) / 3


def equilibrium(rho, ux, uy, out=None):
    """f_i^eq = w_i ρ (1 + c·u/cs² + (c·u)²/(2cs⁴) − u²/(2cs²)), shape (9, *rho.shape).

    Opposite directions share the even part 1 + 4.5(c·u)² − 1.5u² and differ in the sign of 3 c·u, so each of the
    four axis pairs costs one quadratic instead of two.
    """
    rho, ux, uy = np.broadcast_arrays(np.asarray(rho, float), np.asarray(ux, float), np.asarray(uy, float))
    if out is None:
        out = np.empty((9, *rho.shape))
    base = 1 - 1.5 * (ux * ux + uy * uy)
    out[0] = (4 / 9) * rho * base
    for i, cu in ((1, ux), (2, uy), (5, ux + uy), (6, uy - ux)):
        even = W[i] * rho * (base + 4.5 * cu * cu)
        odd = (3 * W[i]) * rho * cu
        np.add(even, odd, out=out[i])
        np.subtract(even, odd, out=out[OPP[i]])
    return out


class Lattice:
    """A rectangular D2Q9 lattice, periodic unless walls (solid nodes) or an inlet and outlet say otherwise.

    solid: boolean (ny, nx); True nodes are walls or obstacles.
    force: a constant body force (Fx, Fy), added by Guo's scheme so the flow it drives is second-order accurate.
    lid: velocity of the top row of solid nodes, for the lid-driven cavity.
    inlet: inflow speed at x = 0 (equilibrium inflow) with a zero-gradient outflow at x = nx − 1.
    """

    def __init__(self, nx, ny, tau, solid=None, force=(0.0, 0.0), lid=0.0, inlet=None, rho0=1.0, u0=(0.0, 0.0)):
        self.nx, self.ny, self.tau = int(nx), int(ny), float(tau)
        self.solid = np.zeros((ny, nx), bool) if solid is None else np.asarray(solid, bool).copy()
        self.force = (float(force[0]), float(force[1]))
        self.lid = float(lid)
        self.inlet = inlet
        ux = np.full((ny, nx), float(u0[0])) if np.isscalar(u0[0]) else np.asarray(u0[0], float)
        uy = np.full((ny, nx), float(u0[1])) if np.isscalar(u0[1]) else np.asarray(u0[1], float)
        rho = np.full((ny, nx), float(rho0))
        ux = np.where(self.solid, 0.0, ux)
        uy = np.where(self.solid, 0.0, uy)
        self.f = equilibrium(rho, ux, uy)
        self.time = 0
        self._links()

    # ------------------------------------------------------------------ geometry

    def _links(self):
        """For each direction i, the fluid nodes whose upstream neighbour x − c_i is solid."""
        fluid = ~self.solid
        self.bounce = [None] + [fluid & np.roll(self.solid, (C[i, 1], C[i, 0]), axis=(0, 1)) for i in range(1, 9)]
        self._bounce_idx = [None] + [np.flatnonzero(m) for m in self.bounce[1:]]
        self._solid_idx = np.flatnonzero(self.solid)
        if self.lid:
            # moving-wall momentum only for links that cross into the top row
            top = np.zeros_like(self.solid)
            top[-1, :] = True
            self.lid_idx = [None] + [np.flatnonzero(fluid & np.roll(top, (C[i, 1], C[i, 0]), axis=(0, 1)))
                                     for i in range(1, 9)]

    def set_solid(self, solid):
        self.solid = np.asarray(solid, bool).copy()
        rho, ux, uy = self.macroscopic()
        self.f = np.where(self.solid[None], equilibrium(np.ones_like(rho), 0 * ux, 0 * uy), self.f)
        self._links()

    # ------------------------------------------------------------------ moments

    def macroscopic(self):
        """Density and velocity. With a body force, u includes the half-step correction F/(2ρ)."""
        f = self.f
        rho = f.sum(axis=0)
        ux = (np.tensordot(CX, f, 1) + 0.5 * self.force[0]) / rho
        uy = (np.tensordot(CY, f, 1) + 0.5 * self.force[1]) / rho
        return rho, ux, uy

    def velocity(self):
        rho, ux, uy = self.macroscopic()
        return np.where(self.solid, 0.0, ux), np.where(self.solid, 0.0, uy)

    def vorticity(self):
        """ω = ∂uy/∂x − ∂ux/∂y by central differences."""
        ux, uy = self.velocity()
        return 0.5 * (np.roll(uy, -1, 1) - np.roll(uy, 1, 1)) - 0.5 * (np.roll(ux, -1, 0) - np.roll(ux, 1, 0))

    # ------------------------------------------------------------------ one step

    def step(self, n=1, record=None):
        """Advance n steps. If record is a callable, it is called with the lattice after every step."""
        for _ in range(int(n)):
            self._step()
            if record is not None:
                record(self)

    def _step(self):
        rho, ux, uy = self.macroscopic()
        feq = equilibrium(rho, ux, uy)
        post = self.f - (self.f - feq) / self.tau
        Fx, Fy = self.force
        if Fx or Fy:
            cu = CX[:, None, None] * ux + CY[:, None, None] * uy
            term = ((CX[:, None, None] - ux) * 3 + 9 * cu * CX[:, None, None]) * Fx
            term += ((CY[:, None, None] - uy) * 3 + 9 * cu * CY[:, None, None]) * Fy
            post += (1 - 0.5 / self.tau) * W[:, None, None] * term
        self.post = post

        f = np.empty_like(post)
        for i in range(9):
            f[i] = np.roll(post[i], (C[i, 1], C[i, 0]), axis=(0, 1))
        flat_f = f.reshape(9, -1)
        flat_post = post.reshape(9, -1)
        for i in range(1, 9):
            idx = self._bounce_idx[i]
            flat_f[i, idx] = flat_post[OPP[i], idx]
            if self.lid and CX[i]:
                # f_i = f*_opp(i) + 6 w_i ρ (c_i · u_wall), with ρ = 1 at the wall
                flat_f[i, self.lid_idx[i]] += 6 * W[i] * CX[i] * self.lid
        if self.inlet is not None:
            ny = self.ny
            f[:, :, 0] = equilibrium(np.ones((ny, 1)), np.full((ny, 1), self.inlet), np.zeros((ny, 1)))[:, :, 0]
            for i in (3, 6, 7):
                f[i, :, -1] = f[i, :, -2]
        flat_f[:, self._solid_idx] = W[:, None]  # solid nodes hold fluid at rest; they never feed back
        self.f = f
        self.time += 1

    # ------------------------------------------------------------------ forces on obstacles

    def obstacle_force(self, mask=None):
        """Force the fluid puts on the solid nodes in mask, by momentum exchange over the last step.

        Each link from a fluid node x into a solid node carries 2 f*_i(x) c_i of momentum, since the population
        arrives with velocity c_i and leaves with −c_i.
        """
        mask = self.solid if mask is None else mask
        Fx = Fy = 0.0
        for i in range(1, 9):
            # links x -> x + c_i with x fluid and x + c_i in mask: those nodes have bounce[opp(i)] set
            into = np.roll(mask, (-C[i, 1], -C[i, 0]), axis=(0, 1)) & ~self.solid
            s = 2 * self.post[i][into].sum()
            Fx += s * CX[i]
            Fy += s * CY[i]
        return Fx, Fy


# ---------------------------------------------------------------------- standard set-ups


def channel(ny, tau, force, nx=4):
    """Plane Poiseuille flow: walls at the top and bottom rows, periodic in x, driven by a body force."""
    solid = np.zeros((ny + 2, nx), bool)
    solid[0] = solid[-1] = True
    return Lattice(nx, ny + 2, tau, solid=solid, force=(force, 0.0))


def poiseuille_exact(ny, tau, force):
    """u(y) = F/(2ν) · y (H − y) with the walls halfway between nodes: H = ny, node j at y = j + ½."""
    nu = nu_for(tau)
    y = np.arange(ny) + 0.5
    return force / (2 * nu) * y * (ny - y)


def taylor_green(n, tau, u0, rho0=1.0):
    """A periodic lattice holding the Taylor–Green vortex ux = −U cos kx sin ky, uy = U sin kx cos ky.

    The density carries the matching pressure p = −ρ U²/4 (cos 2kx + cos 2ky), so the start is consistent.
    """
    k = 2 * np.pi / n
    x = np.arange(n) + 0.0
    X, Y = np.meshgrid(x, x)
    ux = -u0 * np.cos(k * X) * np.sin(k * Y)
    uy = u0 * np.sin(k * X) * np.cos(k * Y)
    p = -rho0 * u0 * u0 / 4 * (np.cos(2 * k * X) + np.cos(2 * k * Y))
    lat = Lattice(n, n, tau, u0=(ux, uy), rho0=rho0)
    lat.f = equilibrium(rho0 + 3 * p, ux, uy)
    return lat


def cavity(n, tau, lid):
    """Lid-driven square cavity: n × n fluid nodes, solid walls all round, the top wall sliding at speed lid."""
    solid = np.zeros((n + 2, n + 2), bool)
    solid[0] = solid[-1] = True
    solid[:, 0] = solid[:, -1] = True
    return Lattice(n + 2, n + 2, tau, solid=solid, lid=lid)


def disk(nx, ny, cx, cy, r):
    y, x = np.mgrid[0:ny, 0:nx]
    return (x - cx) ** 2 + (y - cy) ** 2 <= r * r


def cylinder_tunnel(nx, ny, diameter, re, u, cx=None, cy=None):
    """Flow past a circular cylinder, periodic across the stream, with equilibrium inflow and free outflow."""
    nu = u * diameter / re
    cx = nx / 5 if cx is None else cx
    cy = ny / 2 if cy is None else cy
    solid = disk(nx, ny, cx, cy, diameter / 2)
    lat = Lattice(nx, ny, tau_for(nu), solid=solid, inlet=u, u0=(u, 0.0))
    # a small kick across the stream so the wake starts shedding without waiting for round-off
    y, x = np.mgrid[0:ny, 0:nx]
    kick = 0.05 * u * np.exp(-((x - cx - diameter) ** 2 + (y - cy) ** 2) / diameter**2)
    rho, ux, uy = lat.macroscopic()
    lat.f = np.where(solid[None], lat.f, equilibrium(rho, ux, uy + kick))
    return lat

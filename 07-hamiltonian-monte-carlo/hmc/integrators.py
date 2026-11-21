"""Leapfrog, and the explicit Euler method it is compared against.

Hamilton's equations for H(q, p) = U(q) + ½ pᵀM⁻¹p are dq/dt = M⁻¹p, dp/dt = −∇U(q). Leapfrog splits one
step into three maps:

    p ← p − (ε/2)∇U(q)     a shear: p moves by an amount that depends only on q
    q ← q + ε M⁻¹p         a shear: q moves by an amount that depends only on p
    p ← p − (ε/2)∇U(q)

Each shear's Jacobian is a block-triangular matrix with identity blocks on the diagonal, so its determinant
is 1, and a composition of volume-preserving maps preserves volume. Running the three maps backwards with
−p retraces them exactly, so leapfrog is also reversible. Those two facts are what make the Metropolis
acceptance min(1, e^{−ΔH}) correct; energy conservation only makes it efficient.

Every function here takes the gradient at the starting point and returns the one at the end, so a chain
of trajectories never evaluates ∇U twice at the same point. M is diagonal and given by its inverse.
"""

from __future__ import annotations

import numpy as np


@np.errstate(over="ignore", invalid="ignore")  # a blown-up trajectory shows as a non-finite H, handled by the caller
def leapfrog(q, p, g, eps, n_steps, potential_and_grad, inv_mass, trajectory=False):
    """Returns (q, p, U, g) after n_steps, or with trajectory=True also the (n_steps + 1, d) positions and
    momenta, including the start."""
    q = np.array(q, float)
    p = np.array(p, float)
    qs, ps = [q.copy()], [p.copy()]
    U = None
    for _ in range(n_steps):
        p = p - 0.5 * eps * g
        q = q + eps * inv_mass * p
        U, g = potential_and_grad(q)
        p = p - 0.5 * eps * g
        if trajectory:
            qs.append(q.copy())
            ps.append(p.copy())
    if U is None:
        U = potential_and_grad(q)[0]
    if trajectory:
        return q, p, U, g, np.array(qs), np.array(ps)
    return q, p, U, g


def euler(q, p, g, eps, n_steps, potential_and_grad, inv_mass):
    """Explicit Euler: both updates use the old state. Not a composition of shears, so it doesn't preserve
    volume, and on a harmonic oscillator its energy grows by a factor (1 + ε²ω²) every step."""
    q = np.array(q, float)
    p = np.array(p, float)
    U = None
    for _ in range(n_steps):
        q, p = q + eps * inv_mass * p, p - eps * g
        U, g = potential_and_grad(q)
    if U is None:
        U = potential_and_grad(q)[0]
    return q, p, U, g


@np.errstate(over="ignore", invalid="ignore")
def kinetic(p, inv_mass):
    return 0.5 * float(p @ (inv_mass * p))


def jacobian_determinant(step, z, h=1e-6):
    """det of the Jacobian of a map z = (q, p) → z′, by central differences. Used to check, rather than
    assume, that leapfrog preserves volume and Euler doesn't."""
    z = np.asarray(z, float)
    n = len(z)
    J = np.empty((n, n))
    for j in range(n):
        dz = np.zeros(n)
        dz[j] = h
        J[:, j] = (step(z + dz) - step(z - dz)) / (2 * h)
    return float(np.linalg.det(J))

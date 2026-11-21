import numpy as np
import pytest

from hmc import targets
from hmc.integrators import euler, jacobian_determinant, kinetic, leapfrog

TARGETS = [targets.correlated_2d(0.9), targets.banana(), targets.funnel(4), targets.scaled_gaussian(10)]


def run(t, q, p, eps, n, inv_mass=None):
    inv_mass = np.ones(t.dim) if inv_mass is None else inv_mass
    _, g = t.potential_and_grad(q)
    return leapfrog(q, p, g, eps, n, t.potential_and_grad, inv_mass)


@pytest.mark.parametrize("t", TARGETS, ids=lambda t: t.name)
def test_leapfrog_is_time_reversible(t):
    rng = np.random.default_rng(0)
    q0 = t.exact(1, rng)[0] if t.exact else rng.standard_normal(t.dim)
    p0 = rng.standard_normal(t.dim)
    inv_mass = rng.uniform(0.5, 2, t.dim)
    q1, p1, _, _ = run(t, q0, p0, 0.01, 50, inv_mass)
    q2, p2, _, _ = run(t, q1, -p1, 0.01, 50, inv_mass)  # negate the momentum and run forward again
    np.testing.assert_allclose(q2, q0, atol=1e-10)
    np.testing.assert_allclose(-p2, p0, atol=1e-10)


def test_energy_error_is_second_order_in_the_step_size():
    t = targets.correlated_2d(0.9)
    q0, p0 = np.array([1.0, -0.5]), np.array([0.3, 0.8])
    H0 = t.potential(q0) + kinetic(p0, np.ones(2))

    def max_error(eps):
        n = int(round(2.0 / eps))  # same total time
        _, g = t.potential_and_grad(q0)
        q, p, errs = q0, p0, []
        for _ in range(n):
            q, p, U, g = leapfrog(q, p, g, eps, 1, t.potential_and_grad, np.ones(2))
            errs.append(abs(U + kinetic(p, np.ones(2)) - H0))
        return max(errs)

    e1, e2 = max_error(0.02), max_error(0.01)
    assert 3.6 < e1 / e2 < 4.4  # halving ε quarters the error
    assert e1 < 0.01  # about (εω)²·H/8 with ω ≈ 4.5 in the narrow direction


def test_leapfrog_energy_stays_bounded_where_euler_explodes():
    t = targets.gaussian(np.eye(1))
    q0, p0 = np.array([1.0]), np.array([0.0])
    g0 = t.potential_and_grad(q0)[1]
    _, p, U, _ = leapfrog(q0, p0, g0, 0.1, 1000, t.potential_and_grad, np.ones(1))
    assert abs(U + 0.5 * p @ p - 0.5) < 0.01
    _, p, U, _ = euler(q0, p0, g0, 0.1, 1000, t.potential_and_grad, np.ones(1))
    # Euler multiplies the energy by (1 + ε²) per step: 1.01^1000 ≈ 2.1·10⁴
    assert U + 0.5 * p @ p == pytest.approx(0.5 * 1.01**1000, rel=1e-6)


@pytest.mark.parametrize("t", TARGETS[:3], ids=lambda t: t.name)
def test_leapfrog_preserves_volume_and_euler_does_not(t):
    d = t.dim

    def step(fn, eps, n):
        def f(z):
            q, p = z[:d], z[d:]
            g = t.potential_and_grad(q)[1]
            q1, p1, _, _ = fn(q, p, g, eps, n, t.potential_and_grad, np.ones(d))
            return np.concatenate([q1, p1])
        return f

    z = np.concatenate([np.full(d, 0.3), np.full(d, -0.4)])
    assert jacobian_determinant(step(leapfrog, 0.1, 10), z) == pytest.approx(1.0, abs=1e-6)
    assert abs(jacobian_determinant(step(euler, 0.1, 10), z) - 1.0) > 1e-2


def test_euler_determinant_on_the_oscillator_is_one_plus_eps_squared():
    t = targets.gaussian(np.eye(1))

    def f(z):
        q1, p1, _, _ = euler(z[:1], z[1:], z[:1].copy(), 0.1, 1, t.potential_and_grad, np.ones(1))
        return np.concatenate([q1, p1])

    assert jacobian_determinant(f, np.array([0.7, 0.2])) == pytest.approx(1.01, abs=1e-8)


def test_trajectory_records_every_step():
    t = targets.banana()
    q, p = np.zeros(2), np.ones(2)
    out = leapfrog(q, p, t.potential_and_grad(q)[1], 0.1, 7, t.potential_and_grad, np.ones(2), trajectory=True)
    assert out[4].shape == (8, 2) and out[5].shape == (8, 2)
    np.testing.assert_allclose(out[4][-1], out[0])

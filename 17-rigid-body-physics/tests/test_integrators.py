import numpy as np
import pytest

from rigid.integrators import SpringMass, energy_drift, simulate

SYSTEM = SpringMass(mass=1.0, stiffness=4.0)  # omega = 2 rad/s, period pi
X0, V0 = 1.0, 0.0


def test_exact_solution_conserves_energy():
    t = np.linspace(0, 10, 101)
    x, v = SYSTEM.exact(X0, V0, t)
    e = SYSTEM.energy(x, v)
    assert np.ptp(e) < 1e-12


def test_explicit_euler_gains_energy_every_step():
    _, x, v = simulate(SYSTEM, "explicit", X0, V0, dt=0.01, steps=2000)
    e = SYSTEM.energy(x, v)
    assert np.all(np.diff(e) > 0)  # each step multiplies energy by 1 + (omega dt)^2


@pytest.mark.parametrize(
    "method, bound",
    # Backward-error analysis: the shadow energy differs from E by O(w dt) for symplectic
    # Euler and O((w dt)^2) for Verlet, so these are the sizes of the bounded oscillation.
    [("symplectic", lambda wdt: wdt / 2), ("verlet", lambda wdt: wdt**2 / 4)],
)
def test_symplectic_methods_have_no_secular_drift(method, bound):
    # 1000 periods: the energy error oscillates but its bound does not grow.
    dt = 0.05
    steps = int(1000 * np.pi / dt)
    _, x, v = simulate(SYSTEM, method, X0, V0, dt=dt, steps=steps)
    e = SYSTEM.energy(x, v)
    e0 = SYSTEM.energy(X0, V0)
    first = np.abs(e[: steps // 10] - e0).max()
    last = np.abs(e[-steps // 10 :] - e0).max()
    assert last < 1.05 * first
    assert np.abs(e - e0).max() / e0 < 1.1 * bound(SYSTEM.omega * dt)


@pytest.mark.parametrize("method, order", [("explicit", 1), ("symplectic", 1), ("verlet", 2)])
def test_global_error_order(method, order):
    errors = []
    for dt in (0.01, 0.005):
        steps = round(2.0 / dt)
        t, x, _ = simulate(SYSTEM, method, X0, V0, dt=dt, steps=steps)
        exact, _ = SYSTEM.exact(X0, V0, t)
        errors.append(np.abs(x - exact).max())
    assert np.log2(errors[0] / errors[1]) == pytest.approx(order, abs=0.15)


def test_energy_drift_summary():
    drift = energy_drift(SYSTEM, X0, V0, dt=0.05, periods=100)
    assert drift["explicit"]["final_relative"] > 1.0  # energy more than doubles
    assert drift["verlet"]["max_relative"] < drift["symplectic"]["max_relative"]

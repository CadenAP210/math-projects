import numpy as np

from spectral.fft import ifft
from spectral.ks import KS, lyapunov
from spectral.ns import NS2D


def order(errors, hs):
    return np.polyfit(np.log(hs), np.log(errors), 1)[0]


def _errors(ks, v0, T, hs, scheme):
    ref = getattr(ks, scheme)(v0, 1 / 2048, int(T * 2048))
    return np.array([np.abs(ifft(getattr(ks, scheme)(v0, h, int(round(T / h))) - ref)).max() for h in hs])


def test_both_schemes_are_fourth_order_when_mildly_stiff():
    ks = KS(16, 22.0, dealias=False)  # the largest |L h| is about 4
    v0 = ks.etdrk4(ks.initial("random", 3), 0.05, 1000)
    hs = np.array([0.2, 0.1, 0.05, 0.025])
    for scheme in ("ifrk4", "etdrk4"):
        e = _errors(ks, v0, 2.0, hs, scheme)
        assert np.log2(e[-2] / e[-1]) > 3.7, scheme


def test_stiffness_reduces_the_observed_order():
    """With 64 modes the largest |L h| is over 1000. Both schemes still converge, but the observed order drops
    to 2–3.5 (order reduction; Hochbruck & Ostermann proved it for this ETDRK4), and ETDRK4 stays far more
    accurate because it integrates the linear part of the nonlinear forcing exactly."""
    ks = KS(64, 22.0, dealias=False)
    v0 = ks.etdrk4(ks.initial("random", 3), 0.05, 1000)
    hs = np.array([0.2, 0.1, 0.05, 0.025])
    e_if, e_etd = _errors(ks, v0, 2.0, hs, "ifrk4"), _errors(ks, v0, 2.0, hs, "etdrk4")
    for e in (e_if, e_etd):
        p = np.log2(e[:-1] / e[1:])
        assert np.all(p > 2) and np.all(p < 3.7)
    assert np.all(e_if > 100 * e_etd)


def test_ks_solution_stays_bounded_and_real():
    ks = KS()
    t, U, v = ks.run(300.0)
    assert np.isfinite(U).all()
    assert 2.0 < np.abs(U[len(U) // 2:]).max() < 4.5
    # Mean of u is conserved: the nonlinear term is a derivative.
    assert np.abs(U.mean(axis=1) - U[0].mean()).max() < 1e-10


def test_ks_long_run_does_not_blow_up():
    """Rounding error in the imaginary part grows like e^{t/4} unless v is kept Hermitian."""
    ks = KS(64, 22.0)
    v = ks.etdrk4(ks.initial("random", 1), 0.25, 4000)
    assert np.isfinite(v).all() and np.abs(ifft(v).real).max() < 5


def test_ks_is_chaotic():
    lam, t, logs = lyapunov(KS(64, 22.0), t_end=1500.0)
    assert 0.03 < lam < 0.07


def test_taylor_green_decays_exactly():
    nu, T = 0.05, 2.0
    s = NS2D(32, nu=nu)
    w0 = s.taylor_green()
    w = s.step(w0, 0.05, int(T / 0.05))
    assert np.abs(w - w0 * np.exp(-2 * nu * T)).max() < 1e-12 * np.abs(w0).max()
    assert s.divergence(w) < 1e-12


def test_dealiased_euler_conserves_energy_and_enstrophy():
    s = NS2D(64, nu=0.0)
    w = s.random_field(k_peak=8, seed=3)
    E0, Z0 = s.energy(w), s.enstrophy(w)
    t = 0.0
    while t < 0.5:
        h = s.cfl_step(w, 0.4)
        w = s.step(w, h)
        t += h
    # Galerkin truncation conserves both exactly; what is left is RK4's time-stepping error.
    assert abs(s.energy(w) / E0 - 1) < 1e-7
    assert abs(s.enstrophy(w) / Z0 - 1) < 1e-6


def test_aliasing_creates_energy():
    s = NS2D(64, nu=0.0, dealias=False)
    w = s.random_field(k_peak=8, seed=3)
    E0 = s.energy(w)
    for _ in range(25):
        w = s.step(w, 0.02)
    assert s.energy(w) / E0 - 1 > 1e-3


def test_spectrum_sums_to_energy():
    s = NS2D(64)
    w = s.random_field(seed=1)
    k, E = s.spectrum(w)
    corners = s.energy(w) - E.sum()  # shells beyond N/2 (the corners of the square of modes)
    assert abs(corners) < 1e-6 * s.energy(w)
    assert np.isclose(s.energy(w), 0.5)


def test_energy_budget():
    """In 2-D, dE/dt = −2ν Z exactly: the nonlinear term moves energy between scales but never creates it."""
    s = NS2D(64, nu=5e-4)
    w = s.random_field(k_peak=8, seed=2)
    h = 0.002
    E0, Z0 = s.energy(w), s.enstrophy(w)
    w1 = s.step(w, h, 5)
    dEdt = (s.energy(w1) - E0) / (5 * h)
    assert np.isclose(dEdt, -s.nu * (Z0 + s.enstrophy(w1)), rtol=1e-5)

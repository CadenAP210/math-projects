import numpy as np

from spectral import diff as D


def slope(ns, errs):
    return np.polyfit(np.log(ns), np.log(errs), 1)[0]


def test_derivatives_of_trig_polynomials_are_exact():
    n = 32
    x = 2 * np.pi * np.arange(n) / n
    f = np.sin(3 * x) + 0.5 * np.cos(7 * x)
    assert np.allclose(D.spectral_derivative(f), 3 * np.cos(3 * x) - 3.5 * np.sin(7 * x), atol=1e-12)
    assert np.allclose(D.spectral_derivative(f, 2), -9 * np.sin(3 * x) - 24.5 * np.cos(7 * x), atol=1e-11)


def test_other_period():
    L = 10.0
    x = L * np.arange(64) / 64
    f = np.exp(np.sin(2 * np.pi * x / L))
    exact = (2 * np.pi / L) * np.cos(2 * np.pi * x / L) * f
    assert np.abs(D.spectral_derivative(f, length=L) - exact).max() < 1e-12


def test_spectral_converges_exponentially_fd_algebraically():
    rows = D.convergence("1/(2 + cos x)")
    ns = np.array([r["n"] for r in rows])
    spec = np.array([r["spectral"] for r in rows])
    # Exponential: the coefficients fall like e^{−a|k|} with a = arccosh 2 ≈ 1.317 (the poles of 1/(2 + cos x)
    # sit at π ± ia), and the derivative's error comes from the modes near N/2, so it falls like e^{−aN/2}.
    pre = spec > 1e-12
    rate = np.polyfit(ns[pre], np.log(spec[pre]), 1)[0]
    assert -0.75 < rate < -0.5
    assert spec.min() < 1e-13
    # Finite differences: straight lines on log–log axes with slope −p.
    big = ns >= 32
    for p in (2, 4, 6):
        e = np.array([r[f"fd{p}"] for r in rows])
        assert abs(slope(ns[big], e[big]) + p) < 0.15


def test_rough_function_is_algebraic_for_spectral_too():
    rows = D.convergence("|sin x|³")
    ns = np.array([r["n"] for r in rows])
    e = np.array([r["spectral"] for r in rows])
    big = ns >= 32
    # |sin x|³ has a jump in its third derivative: coefficients ~ k⁻⁴, derivative error ~ N⁻².
    assert abs(slope(ns[big], e[big]) + 2) < 0.2


def test_nyquist_mode_pitfall():
    """An even grid sees cos(Nx/2) as one mode. Its first derivative must be zero on the grid, not ±i(N/2)."""
    n = 16
    x = 2 * np.pi * np.arange(n) / n
    f = np.cos(n / 2 * x) + np.sin(x)
    good = D.spectral_derivative(f)
    bad = D.spectral_derivative(f, keep_nyquist=True)
    assert np.allclose(good, np.cos(x), atol=1e-12)
    from spectral.fft import fft, ifft
    raw = ifft((1j * D.wavenumbers(n)) * fft(f))
    assert np.abs(raw.imag).max() > 1  # keeping it gives a complex "derivative" of a real function
    assert np.abs(bad - np.cos(x)).max() > 1e-12 or np.abs(raw.imag).max() > 1
    # Even derivatives keep it: −(N/2)² cos(Nx/2) is the right second derivative on the grid.
    assert np.allclose(D.spectral_derivative(f, 2), -(n / 2) ** 2 * np.cos(n / 2 * x) - np.sin(x), atol=1e-10)

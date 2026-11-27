import warnings

import numpy as np
import pytest

from fcast import holtwinters as HW


def seasonal_series(n=24 * 7 * 6, seed=0, mult=False):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    shape = 1 + 0.3 * np.sin(2 * np.pi * t / 24) + 0.1 * np.cos(4 * np.pi * t / 24)
    level = 100 + 0.02 * t
    y = level * shape if mult else level + 30 * (shape - 1)
    return y + rng.standard_normal(n) * 2


def test_recursion_matches_statsmodels_with_known_states():
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    y = seasonal_series()
    for seasonal in ("add", "mul"):
        l0, b0, s0 = HW.initial_states(y, 24, seasonal)
        a, bs, g, phi = 0.3, 0.1, 0.2, 0.95
        f, *_ = HW.run(y, 24, seasonal, a, a * bs, g, phi, True, l0, b0, s0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal=seasonal, seasonal_periods=24,
                                     initialization_method="known", initial_level=l0, initial_trend=b0,
                                     initial_seasonal=s0)
            r = m.fit(smoothing_level=a, smoothing_trend=bs, smoothing_seasonal=g, damping_trend=phi, optimized=False)
        np.testing.assert_allclose(f, r.fittedvalues, rtol=1e-9)


def test_fit_beats_fixed_weights_and_reports_admissible_weights():
    y = seasonal_series()
    fit = HW.fit(y, 24, "add")
    assert 0 < fit.alpha < 1 and 0 <= fit.gamma < 1 - fit.alpha and 0.8 <= fit.phi <= 0.98
    l0, b0, s0 = HW.initial_states(y, 24, "add")
    f, *_ = HW.run(y, 24, "add", 0.5, 0.05, 0.3, 0.9, True, l0, b0, s0)
    assert fit.sse < float(np.sum((y[24:] - f[24:]) ** 2))


def test_additive_variance_formula_matches_simulation():
    y = seasonal_series()
    fit = HW.fit(y, 24, "add")
    Y = HW.simulate(fit, 60, n_paths=40000, rng=np.random.default_rng(1))
    np.testing.assert_allclose(Y.var(axis=0), HW.variance_additive(fit, 60), rtol=0.04)
    np.testing.assert_allclose(Y.mean(axis=0), HW.point(fit, 60), atol=0.1)


def test_multiplicative_fits_multiplicative_data_better():
    y = seasonal_series(mult=True)
    add, mul = HW.fit(y, 24, "add"), HW.fit(y, 24, "mul")
    assert mul.sse < add.sse


def test_refilter_with_same_data_reproduces_states():
    y = seasonal_series()
    fit = HW.fit(y, 24, "mul")
    again = HW.refilter(fit, y)
    assert again.level == pytest.approx(fit.level)
    np.testing.assert_allclose(again.season, fit.season)

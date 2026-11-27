import warnings

import numpy as np
import pytest

from fcast import arima as M

sx = pytest.importorskip("statsmodels.tsa.statespace.sarimax")


def seasonal_sample(n=1500, seed=1):
    rng = np.random.default_rng(seed)
    s = 24
    e = rng.standard_normal(n + 300)
    z = np.zeros(n + 300)
    for t in range(s + 2, n + 300):
        z[t] = 0.5 * z[t - 1] + z[t - s] - 0.5 * z[t - s - 1] + e[t] - 0.6 * e[t - s]
    return z[300:]


def test_parameter_map_round_trip_and_stationarity():
    rng = np.random.default_rng(0)
    for _ in range(50):
        u = rng.normal(0, 2, 4)
        phi = M.pacf_to_ar(u)
        roots = np.roots(np.r_[-phi[::-1], 1.0])
        assert np.all(np.abs(roots) > 1)
        np.testing.assert_allclose(M.ar_to_pacf(phi), np.clip(u, -np.arctanh(0.99), np.arctanh(0.99)), atol=1e-8)


def test_stationary_covariance_solves_lyapunov():
    T, R = M.system(np.array([0.5, -0.3, 0.1]), np.array([0.4]))
    P = M.stationary_cov(T, np.outer(R, R))
    np.testing.assert_allclose(P, T @ P @ T.T + np.outer(R, R), atol=1e-12)


def test_arma_likelihood_matches_statsmodels():
    rng = np.random.default_rng(1)
    e = rng.standard_normal(2100)
    w = np.zeros(2100)
    for t in range(2, 2100):
        w[t] = 0.6 * w[t - 1] - 0.2 * w[t - 2] + e[t] + 0.4 * e[t - 1]
    y = w[100:] + 5
    fit = M.fit(y, M.Order(2, 0, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = sx.SARIMAX(y, order=(2, 0, 1), trend="c").fit(disp=0)
    assert fit.loglik == pytest.approx(ref.llf, abs=1e-3)
    np.testing.assert_allclose(fit.phi, ref.params[1:3], atol=1e-3)
    np.testing.assert_allclose(fit.theta, ref.params[3:4], atol=1e-3)


def test_seasonal_arima_matches_statsmodels():
    z = seasonal_sample()
    order = M.Order(1, 0, 0, 0, 1, 1, 24)
    fit = M.fit(z, order)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = sx.SARIMAX(z, order=(1, 0, 0), seasonal_order=(0, 1, 1, 24), simple_differencing=True).fit(disp=0)
        full = sx.SARIMAX(z, order=(1, 0, 0), seasonal_order=(0, 1, 1, 24)).fit(disp=0)
    assert fit.loglik == pytest.approx(ref.llf, abs=1e-3)
    assert fit.phi[0] == pytest.approx(ref.params[0], abs=1e-3)
    assert fit.theta[23] == pytest.approx(ref.params[1], abs=1e-3)
    f = M.forecast(fit, z, 48)
    ref_f = full.get_forecast(48)
    np.testing.assert_allclose(f["mean"], ref_f.predicted_mean, atol=5e-3)
    np.testing.assert_allclose(f["sd"], np.sqrt(ref_f.var_pred_mean), rtol=5e-3)


def test_regression_with_arma_errors_matches_statsmodels():
    rng = np.random.default_rng(4)
    n = 1200
    X = np.column_stack([np.sin(np.arange(n) / 9), rng.standard_normal(n)])
    e = rng.standard_normal(n)
    u = np.zeros(n)
    for t in range(1, n):
        u[t] = 0.7 * u[t - 1] + e[t]
    y = 3 + X @ np.array([2.0, -1.0]) + u
    fit = M.fit(y, M.Order(1, 0, 0), X=X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = sx.SARIMAX(y, exog=X, order=(1, 0, 0), trend="c").fit(disp=0)
    assert fit.loglik == pytest.approx(ref.llf, abs=1e-3)
    np.testing.assert_allclose(fit.beta[1:], ref.params[1:3], atol=2e-3)
    Xf = np.column_stack([np.sin(np.arange(n, n + 12) / 9), np.zeros(12)])
    f = M.forecast(fit, y, 12, X=X, Xf=Xf)
    np.testing.assert_allclose(f["mean"], ref.get_forecast(12, exog=Xf).predicted_mean, atol=5e-3)


def test_refilter_reproduces_fit_state():
    z = seasonal_sample(800, seed=5)
    order = M.Order(1, 0, 0, 0, 1, 1, 24)
    fit = M.fit(z, order)
    again = M.refilter(fit, z)
    np.testing.assert_allclose(again.filt.a, fit.filt.a, atol=1e-12)

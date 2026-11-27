import warnings

import numpy as np
import pytest

from fcast import acf as A
from fcast import ar as AR

sm = pytest.importorskip("statsmodels.tsa.stattools")


def arma_sample(n=3000, seed=1):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n + 200)
    w = np.zeros(n + 200)
    for t in range(2, n + 200):
        w[t] = 0.6 * w[t - 1] - 0.2 * w[t - 2] + e[t] + 0.4 * e[t - 1]
    return w[200:] + 5


def test_acf_pacf_match_statsmodels():
    y = arma_sample()
    np.testing.assert_allclose(A.acf(y, 40), sm.acf(y, nlags=40, fft=True), atol=1e-12)
    np.testing.assert_allclose(A.pacf(y, 40), sm.pacf(y, nlags=40, method="ldb"), atol=1e-12)


def test_adf_and_kpss_match_statsmodels():
    y = arma_sample()
    walk = np.cumsum(np.random.default_rng(2).standard_normal(3000))
    for x in (y, walk):
        assert A.adf(x, lags=6)["stat"] == pytest.approx(sm.adfuller(x, maxlag=6, autolag=None)[0], rel=1e-10)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = sm.kpss(x, nlags=12)[0]
        assert A.kpss(x, lags=12)["stat"] == pytest.approx(ref, rel=1e-10)
    assert A.adf(y)["unit_root_rejected_5"] and not A.adf(walk)["unit_root_rejected_5"]
    assert not A.kpss(y)["stationarity_rejected_5"] and A.kpss(walk)["stationarity_rejected_5"]


def test_adf_critical_values_match_statsmodels():
    x = arma_sample(800)
    crit = sm.adfuller(x, maxlag=4, autolag=None)[4]
    mine = A.adf(x, lags=4)["crit"]
    assert mine[0.05] == pytest.approx(crit["5%"], abs=1e-3)
    assert mine[0.01] == pytest.approx(crit["1%"], abs=1e-3)


def test_ljung_box_matches_statsmodels():
    from statsmodels.stats.diagnostic import acorr_ljungbox

    y = arma_sample()
    q, p = A.ljung_box(y, 20, dof=0)
    ref = acorr_ljungbox(y, lags=[20])
    assert q == pytest.approx(float(ref["lb_stat"].iloc[0]), rel=1e-10)
    assert p == pytest.approx(float(ref["lb_pvalue"].iloc[0]), abs=1e-12)
    for x, k in ((3.0, 2), (40.0, 30), (0.5, 7)):
        from scipy.stats import chi2

        assert A.chi2_sf(x, k) == pytest.approx(chi2.sf(x, k), rel=1e-10)


def test_durbin_levinson_solves_yule_walker():
    y = arma_sample()
    g = A.acovf(y, 8)
    phi, _, _ = A.durbin_levinson(g, 8)
    Gm = np.array([[g[abs(i - j)] for j in range(8)] for i in range(8)])
    np.testing.assert_allclose(Gm @ phi, g[1:9], atol=1e-12)


def test_yule_walker_and_least_squares_agree():
    y = arma_sample(20000, seed=3)
    yw, ls = AR.yule_walker(y, 4), AR.least_squares(y, 4)
    np.testing.assert_allclose(yw.phi, ls.phi, atol=5e-3)
    assert yw.mean == pytest.approx(ls.mean, abs=0.02)
    assert AR.is_stationary(yw.phi)


def test_ar_forecast_matches_statsmodels():
    from statsmodels.tsa.ar_model import AutoReg

    y = arma_sample()
    fit = AR.least_squares(y, 3)
    ref = AutoReg(y, lags=3, trend="c").fit()
    np.testing.assert_allclose(fit.phi, ref.params[1:], atol=1e-10)
    mean, _ = AR.forecast(fit, y, 10)
    np.testing.assert_allclose(mean, ref.predict(start=len(y), end=len(y) + 9), atol=1e-8)

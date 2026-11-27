import numpy as np
import pytest
from scipy import integrate, stats

from folio import dist, risk


def test_historical_cvar_is_the_rockafellar_uryasev_minimum():
    r = np.random.default_rng(0).standard_t(4, 1000) * 0.01
    v, c = risk.historical(r, 0.95)
    L = -r
    grid = np.linspace(v - 0.01, v + 0.01, 4001)
    obj = grid + np.maximum(L[None, :] - grid[:, None], 0).mean(1) / 0.05
    assert c == pytest.approx(obj.min(), abs=1e-7)
    assert c <= obj.min() + 1e-12
    # 5% of 1000 = 50 losses at or above VaR; CVaR is their mean when αT is an integer
    assert c == pytest.approx(np.sort(L)[-50:].mean(), rel=1e-12)


def test_normal_var_and_es_formulas():
    r = np.random.default_rng(1).normal(0.0005, 0.012, 5000)
    v, c = risk.normal(r, 0.99)
    mu, sd = r.mean(), r.std(ddof=1)
    assert v == pytest.approx(-stats.norm.ppf(0.01, mu, sd))
    es = -integrate.quad(lambda x: x * stats.norm.pdf(x, mu, sd), -np.inf, stats.norm.ppf(0.01, mu, sd))[0] / 0.01
    assert c == pytest.approx(es, rel=1e-8)


def test_student_t_expected_shortfall_by_integration():
    r = 0.01 * np.random.default_rng(2).standard_t(4, 4000)
    from folio.stats import fit_t

    f = fit_t(r)
    v, c = risk.student_t(r, 0.975, f)
    q = stats.t.ppf(0.025, f.nu, f.loc, f.scale)
    assert v == pytest.approx(-q, rel=1e-9)
    es = -integrate.quad(lambda x: x * stats.t.pdf(x, f.nu, f.loc, f.scale), -np.inf, q, epsabs=1e-15, epsrel=1e-13, limit=500)[0] / 0.025
    assert c == pytest.approx(es, rel=1e-7)


def test_rolling_historical_equals_direct_computation():
    r = np.random.default_rng(3).standard_normal(900) * 0.01
    s, v, c = risk.rolling_var(r, 0.99, 250, "historical")
    for i in [0, 1, 77, 400, len(v) - 1]:
        vv, cc = risk.historical(r[s + i - 250 : s + i], 0.99)
        assert v[i] == pytest.approx(vv, abs=1e-15)
        assert c[i] == pytest.approx(cc, rel=1e-12)


def test_rolling_normal_matches_window_formula():
    r = np.random.default_rng(4).standard_normal(700) * 0.01
    s, v, c = risk.rolling_var(r, 0.95, 100, "normal")
    vv, cc = risk.normal(r[s + 50 - 100 : s + 50], 0.95)
    assert v[50] == pytest.approx(vv, rel=1e-10)
    assert c[50] == pytest.approx(cc, rel=1e-10)


def test_forecasts_use_only_the_past():
    r = np.random.default_rng(5).standard_normal(800) * 0.01
    for m in risk.METHODS:
        s, v1, _ = risk.rolling_var(r, 0.99, 300, m)
        r2 = r.copy()
        r2[600:] *= 5
        _, v2, _ = risk.rolling_var(r2, 0.99, 300, m)
        np.testing.assert_array_equal(v1[: 600 - s + 1], v2[: 600 - s + 1])


def test_kupiec_statistic():
    lr, p = risk.kupiec(18, 1000, 0.01)
    ph = 0.018
    expect = -2 * (982 * np.log(0.99) + 18 * np.log(0.01) - 982 * np.log(1 - ph) - 18 * np.log(ph))
    assert lr == pytest.approx(expect)
    assert p == pytest.approx(stats.chi2.sf(expect, 1))
    assert risk.kupiec(10, 1000, 0.01)[0] == pytest.approx(0, abs=1e-12)
    assert risk.kupiec(0, 500, 0.01)[0] == pytest.approx(-2 * 500 * np.log(0.99))


def test_christoffersen_detects_clustering():
    rng = np.random.default_rng(6)
    iid = rng.random(5000) < 0.02
    assert risk.christoffersen(iid)[1] > 0.01
    clustered = np.zeros(5000, bool)
    for s in rng.choice(4990, 25, replace=False):
        clustered[s : s + 4] = True
    assert risk.christoffersen(clustered)[1] < 1e-6


def test_basel_zones():
    hits = np.zeros(300, bool)
    hits[[10, 20, 30, 40, 50]] = True  # 5 in the first windows → yellow
    z = risk.basel_zones(hits)
    assert z["yellow"] > 0 and z["red"] == 0 and sum(z.values()) == 51


def test_correct_model_passes_and_normal_fails_on_t_data():
    rng = np.random.default_rng(7)
    r = 0.01 * rng.standard_t(3, 6000) / np.sqrt(3)
    s, v, _ = risk.rolling_var(r, 0.99, 500, "historical")
    assert risk.backtest(r[s:], v).kupiec_p > 0.01
    s, v, _ = risk.rolling_var(r, 0.995, 500, "normal")
    assert risk.backtest(r[s:], v, 0.995).kupiec_p < 0.01


def test_monte_carlo_normal_close_to_parametric():
    rng = np.random.default_rng(8)
    Lc = rng.standard_normal((4, 4)) * 0.005
    R = rng.standard_normal((2000, 4)) @ Lc.T
    w = np.full(4, 0.25)
    v, c = risk.monte_carlo(R, w, 0.99, 200_000)
    port = R @ w
    vn, cn = risk.normal(port, 0.99)
    assert v == pytest.approx(vn, rel=0.03)
    assert c == pytest.approx(cn, rel=0.03)


def test_cornish_fisher_reduces_to_normal_without_skew_or_kurtosis():
    z = dist.norm_ppf((np.arange(1, 20001) - 0.5) / 20000)  # exact normal quantiles: S = 0, K ≈ 0
    assert risk.cornish_fisher(0.01 * z, 0.99) == pytest.approx(risk.normal(0.01 * z, 0.99)[0], rel=2e-3)

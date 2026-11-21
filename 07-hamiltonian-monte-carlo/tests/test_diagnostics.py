import numpy as np
import pytest

from hmc import diagnostics as D


def ar1(phi, n, chains=4, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    x = np.zeros((chains, n))
    e = rng.standard_normal((chains, n))
    x[:, 0] = e[:, 0] / np.sqrt(1 - phi**2)
    for t in range(1, n):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    x[0] += shift
    return x


def test_autocorrelation_of_ar1_is_geometric():
    rho = D.autocorrelation(ar1(0.8, 200_000, chains=1)[0], max_lag=5)
    np.testing.assert_allclose(rho, 0.8 ** np.arange(6), atol=0.01)


def test_ess_of_ar1_matches_theory():
    # τ = (1 + φ)/(1 − φ) for an AR(1) process
    x = ar1(0.7, 20_000)
    assert D.ess(x, "mean") == pytest.approx(x.size * 0.3 / 1.7, rel=0.08)


def test_ess_of_independent_draws_is_about_n():
    x = np.random.default_rng(1).standard_normal((4, 5000))
    assert D.ess(x) == pytest.approx(20_000, rel=0.06)


def test_rhat_flags_a_chain_that_disagrees():
    assert D.rhat(ar1(0.5, 2000)) < 1.01
    assert D.rhat(ar1(0.5, 2000, shift=2.0)) > 1.1


def test_split_rhat_flags_a_drifting_single_chain():
    x = np.linspace(0, 5, 2000)[None, :] + np.random.default_rng(2).standard_normal((1, 2000))
    assert D.rhat(x) > 1.5


def test_ranks_average_ties():
    np.testing.assert_allclose(D._ranks(np.array([[3.0, 1.0, 3.0, 2.0]])), [[3.5, 1.0, 3.5, 2.0]])


@pytest.mark.parametrize("seed", range(3))
def test_agrees_with_arviz(seed):
    stats = pytest.importorskip("arviz_stats.base").array_stats
    x = np.round(ar1(0.9, 1001, seed=seed, shift=0.3 * seed), 1)  # odd length, ties from rounding
    kw = dict(chain_axis=0, draw_axis=1)
    assert D.ess(x, "bulk") == pytest.approx(stats.ess(x, method="bulk", **kw), rel=1e-10)
    assert D.ess(x, "tail") == pytest.approx(stats.ess(x, method="tail", prob=(0.05, 0.95), **kw), rel=1e-10)
    assert D.ess(x, "mean") == pytest.approx(stats.ess(x, method="mean", **kw), rel=1e-10)
    assert D.rhat(x) == pytest.approx(stats.rhat(x, method="rank", **kw), rel=1e-10)


def test_summary_reports_every_parameter():
    rows = D.summary(np.random.default_rng(3).standard_normal((2, 500, 3)), ["a", "b", "c"])
    assert [r["label"] for r in rows] == ["a", "b", "c"]
    assert all(abs(r["mean"]) < 0.15 and 0.9 < r["sd"] < 1.1 and r["rhat"] < 1.02 for r in rows)

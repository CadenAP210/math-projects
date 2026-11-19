import numpy as np
import pytest

from pricer import black_scholes as bs
from pricer.monte_carlo import european, gbm_paths

S, K, T, R, SIG, Q = 100.0, 105.0, 0.75, 0.04, 0.25, 0.01


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("method", ["plain", "antithetic", "control", "both"])
def test_every_method_agrees_with_the_closed_form(kind, method):
    est = european(S, K, T, R, SIG, Q, kind, n=200_000, method=method, rng=np.random.default_rng(1))
    exact = bs.price(S, K, T, R, SIG, Q, kind)
    assert abs(est.price - exact) < 4 * est.stderr


def test_standard_error_halves_when_samples_quadruple():
    errs = [european(S, K, T, R, SIG, Q, n=n, rng=np.random.default_rng(2)).stderr for n in (10_000, 40_000, 160_000)]
    assert errs[0] / errs[1] == pytest.approx(2, rel=0.05)
    assert errs[1] / errs[2] == pytest.approx(2, rel=0.05)


def test_the_standard_error_is_honest():
    # Across 400 independent runs, the spread of the estimates matches the reported standard error.
    rng = np.random.default_rng(3)
    runs = [european(S, K, T, R, SIG, Q, n=2_000, rng=rng) for _ in range(400)]
    spread = np.std([r.price for r in runs])
    assert np.mean([r.stderr for r in runs]) == pytest.approx(spread, rel=0.1)


def test_variance_reduction_lowers_the_error_per_unit_of_work():
    # Compare at equal numbers of normal draws: antithetic pairs use half as many.
    se = {m: european(S, K, T, R, SIG, Q, n=100_000, method=m, rng=np.random.default_rng(4)).stderr
          for m in ("plain", "antithetic", "control", "both")}
    assert se["antithetic"] < se["plain"]
    assert se["control"] < 0.5 * se["plain"]
    assert se["both"] < se["control"]


def test_gbm_paths_have_the_right_log_moments():
    paths = gbm_paths(S, T, R, SIG, Q, steps=50, n=100_000, rng=np.random.default_rng(5))
    assert paths.shape == (100_000, 51)
    log_ret = np.log(paths[:, -1] / S)
    assert log_ret.mean() == pytest.approx((R - Q - SIG**2 / 2) * T, abs=4 * SIG * np.sqrt(T) / np.sqrt(1e5))
    assert log_ret.var() == pytest.approx(SIG**2 * T, rel=0.02)
    # The discounted stock is a martingale under the risk-neutral measure.
    disc = np.exp(-(R - Q) * T) * paths[:, -1]
    assert disc.mean() == pytest.approx(S, rel=3e-3)

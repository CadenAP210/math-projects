import numpy as np
import pytest

from folio import backtest as B


def _market(T=800, n=5, seed=0):
    rng = np.random.default_rng(seed)
    R = rng.normal(0.0003, 0.01, (T, n))
    import datetime as dt

    d0 = dt.date(2010, 1, 4)
    dates = np.array([(d0 + dt.timedelta(days=int(i * 1.4))).isoformat() for i in range(T)])
    return R, np.zeros(T), dates


def test_strategies_never_see_the_future():
    R, rf, dates = _market()
    seen = []

    def spy(past, ctx):
        seen.append(past.copy())
        return np.full(past.shape[1], 0.2)

    res = B.run(R, rf, dates, spy, lookback=250)
    for t, past in zip(res.rebalance_at, seen):
        np.testing.assert_array_equal(past, R[t - 250 : t])
    # changing everything from a rebalance date on can't change the weights chosen on that date
    R2 = R.copy()
    t = res.rebalance_at[5]
    R2[t:] = 3 * R[t:] + 0.002
    for name, strat in B.strategies(["SPY", "IEF", "A", "B", "C"]).items():
        if "CVaR" in name:
            continue
        a = B.run(R, rf, dates, strat, lookback=250)
        b = B.run(R2, rf, dates, strat, lookback=250)
        np.testing.assert_allclose(a.weights[:6], b.weights[:6], err_msg=name)


def test_window_is_read_only():
    R, rf, dates = _market()

    def cheat(past, ctx):
        past[-1] = 0
        return np.full(past.shape[1], 0.2)

    with pytest.raises(ValueError):
        B.run(R, rf, dates, cheat)


def test_buy_and_hold_without_rebalancing_matches_wealth():
    R, rf, dates = _market(seed=1)
    w0 = np.array([0.1, 0.2, 0.3, 0.15, 0.25])
    res = B.run(R, rf, dates, B.fixed(w0), lookback=10, cost_bps=0, rebalance=np.array([10]))
    wealth = (w0 * np.exp(R[10:].cumsum(0))).sum(1)
    np.testing.assert_allclose(np.cumprod(1 + res.returns), wealth, rtol=1e-12)


def test_costs_are_bps_times_turnover():
    R, rf, dates = _market(seed=2)
    a = B.run(R, rf, dates, B.equal_weight, cost_bps=0)
    b = B.run(R, rf, dates, B.equal_weight, cost_bps=25)
    assert b.cost_paid == pytest.approx(25e-4 * b.turnover.sum())
    assert b.turnover[0] == pytest.approx(1.0)  # from cash into the portfolio
    np.testing.assert_allclose((a.returns - b.returns).sum(), b.cost_paid, rtol=1e-12)


def test_month_starts():
    d = np.array(["2020-01-30", "2020-01-31", "2020-02-03", "2020-02-04", "2020-03-02"])
    np.testing.assert_array_equal(B.month_starts(d), [0, 2, 4])


def test_summary_fields():
    R, rf, dates = _market(seed=3)
    s = B.run(R, rf, dates, B.equal_weight).summary(n_boot=200)
    assert s["sharpe_lo"] < s["sharpe"] < s["sharpe_hi"]
    assert 0 <= s["max_drawdown"] < 1

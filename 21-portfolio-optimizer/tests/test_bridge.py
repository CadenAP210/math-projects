import json

import numpy as np
import pytest

from web import bridge


@pytest.fixture(scope="module")
def info():
    return bridge.warm()


def call(fn, **kw):
    """Go through dispatch, as the page does, so the result must survive strict JSON."""
    return json.loads(bridge.dispatch(fn, json.dumps(kw)))


def test_warm(info):
    assert len(info["tickers"]) == 31
    assert info["T"] == 4939
    assert info["months"] == sorted(info["months"])


def test_tails_spy():
    d = call("tails", ticker="SPY")
    assert d["T"] == 4939
    assert d["worst"]["date"] == "2020-03-16"
    rows = {r["k"]: r for r in d["tails"]}
    assert rows[4]["seen"] == 37 and rows[4]["expected"] < 1


def test_frontier_budget_and_target(info):
    end = info["months"][-20]
    d = call("frontier", end=end, long_only=True, target=0.1)
    w = np.array(d["w"])
    assert abs(w.sum() - 1) < 1e-9 and w.min() > -1e-9
    assert abs(d["point"][1] - d["target"]) < 1e-6
    assert d["after"]["days"] == 252


def test_frontier_uses_only_the_window(info):
    """Changing returns after the window end must not change the chosen weights."""
    end = info["months"][-30]
    before = call("frontier", end=end, target=0.08)["w"]
    m = bridge._market()
    saved = m.R.copy()
    try:
        m.R[end:] = 3 * m.R[end:] + 0.002
        after = call("frontier", end=end, target=0.08)["w"]
    finally:
        m.R[:] = saved
    np.testing.assert_allclose(before, after, atol=1e-12)


def test_covariance(info):
    d = call("covariance", end=info["months"][-1])
    assert len(d["eigen"]) == 31
    assert abs(sum(d["eigen"]) - 31) < 1e-8
    assert d["mp"][0] < 1 < d["mp"][1]


def test_var_historical():
    d = call("var", portfolio="SPY", method="historical", alpha=0.99, window=500)
    assert d["backtest"]["exceedances"] == 56
    assert len(d["hits"]) == 56


def test_parity_equal_shares(info):
    d = call("parity", end=info["months"][-1])
    rc = np.array(d["rows"]["risk_parity"]["rc"])
    np.testing.assert_allclose(rc, 1 / 31, atol=1e-8)


def test_black_litterman_no_views_is_equal_weight(info):
    d = call("black_litterman", views=[], end=info["months"][-1])
    np.testing.assert_allclose(d["w_long"], 1 / 31, atol=1e-6)
    np.testing.assert_allclose(d["mu"], d["pi"], atol=1e-12)


def test_black_litterman_view_moves_the_spread(info):
    end = info["months"][-1]
    t = info["tickers"]
    d = call("black_litterman", views=[{"long": "XLK", "short": "XLU", "q": 0.05, "conf": 1}], end=end)
    k, u = t.index("XLK"), t.index("XLU")
    assert d["mu"][k] - d["mu"][u] > d["pi"][k] - d["pi"][u]


def test_cvar_lp_beats_min_variance_on_cvar(info):
    d = call("cvar_lp", alpha=0.95, lookback=252, end=info["months"][-1])
    r = d["rows"]
    assert r["min_cvar"]["cvar"] <= r["min_var"]["cvar"] + 1e-6
    assert r["min_cvar"]["cvar"] <= r["equal"]["cvar"]


def test_backtest_small():
    d = call("backtest", names=["1/N", "Risk parity"], n_boot=100, cost_bps=10)
    assert set(d["series"]) == {"1/N", "Risk parity"}
    s = d["series"]["1/N"]["summary"]
    assert s["sharpe_lo"] < s["sharpe"] < s["sharpe_hi"]

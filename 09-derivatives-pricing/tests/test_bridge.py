import json

import pytest

from web.bridge import dispatch

ARGS = {"S": 100.0, "K": 105.0, "T": 0.75, "r": 0.04, "sigma": 0.25, "q": 0.01}


def call(fn, **args):
    return json.loads(dispatch(fn, json.dumps(args)))


def test_european_three_ways_agree():
    out = call("price", **ARGS, kind="put", mc_draws=100_000)
    assert out["pde"]["price"] == pytest.approx(out["closed"]["price"], abs=2e-3)
    assert abs(out["mc"]["price"] - out["closed"]["price"]) < 4 * out["mc"]["stderr"]
    assert len(out["curve"]["s"]) == len(out["curve"]["v"]) == out["pde"]["nodes"]


def test_american_put_three_ways():
    out = call("price", **ARGS, kind="put", style="american", mc_draws=40_000)
    assert out["pde"]["price"] == pytest.approx(out["closed"]["price"], abs=5e-3)  # PDE vs binomial tree
    assert out["mc"]["price"] < out["pde"]["price"] + 4 * out["mc"]["stderr"]
    assert out["pde"]["boundary"] < 105


def test_greeks_rows_and_the_zero_pathwise_gamma():
    out = call("greeks", **ARGS, draws=50_000)
    rows = {r["name"]: r for r in out["rows"]}
    assert set(rows) == {"delta", "vega", "rho", "theta", "gamma"}
    assert rows["gamma"]["autodiff"]["value"] == 0.0
    lr = rows["gamma"]["likelihood_ratio"]
    assert abs(lr["value"] - rows["gamma"]["closed"]) < 4 * lr["stderr"]
    d = rows["delta"]
    assert abs(d["autodiff"]["value"] - d["closed"]) < 4 * d["autodiff"]["stderr"]


def test_chain_calibrate_and_smile():
    ch = call("chain")
    assert ch["spot"] == pytest.approx(730.2) and len(ch["expiries"]) > 15
    fit = call("calibrate")
    assert fit["rmse_vol"] < 0.01
    e = ch["expiries"][5]
    sm = call("smile", T=e["T"], r=e["r"], q=e["q"], kmin=min(e["strikes"]), kmax=max(e["strikes"]))
    assert len(sm["vols"]) == 90 and all(v is None or 0.05 < v < 1 for v in sm["vols"])

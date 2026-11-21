import json

import numpy as np
import pytest

from web import bridge


def call(fn, **kw):
    return json.loads(bridge.dispatch(fn, json.dumps(kw)))


@pytest.mark.parametrize("name", ["gaussian", "banana", "funnel"])
def test_density_grid_peaks_at_zero(name):
    out = call("density", name=name, n=40)
    grid = np.array(out["logp"])
    assert grid.shape == (40, 40) and grid.max() == 0


@pytest.mark.parametrize("method", ["rwm", "hmc", "nuts"])
def test_chain2d_returns_draws_and_paths(method):
    out = call("chain2d", name="banana", method=method, n_draws=30, seed=1, warmup=100)
    assert len(out["draws"]) == 30 and len(out["accept"]) == 30
    if method == "rwm":
        assert out["paths"] is None
    else:
        assert len(out["paths"]) == 30
        for path, q in zip(out["paths"], out["draws"]):
            assert min(np.hypot(*(np.array(path) - q).T)) < 1e-3  # each draw is a point on its trajectory


def test_funnel_is_drawn_with_v_upwards():
    out = call("chain2d", name="funnel", method="nuts", n_draws=200, seed=2, warmup=200)
    d = np.array(out["draws"])
    assert d[:, 1].std() > 1.0  # v (sd 3) on the vertical axis


def test_flick_conserves_energy_roughly():
    out = call("flick", name="gaussian", q=[1.0, 0.5], p=[0.5, -1.0], step_size=0.05, n_steps=60)
    assert len(out["path"]) == 61 and abs(out["dH"]) < 0.05


def test_phase_area_kept_by_leapfrog_not_euler():
    lf = call("phase", method="leapfrog", step_size=0.3, n_steps=20, n_points=120)
    eu = call("phase", method="euler", step_size=0.3, n_steps=20, n_points=120)
    assert abs(lf["area"][-1] / lf["area"][0] - 1) < 0.01
    assert eu["area"][-1] / eu["area"][0] > 1.5


def test_reverse_returns_to_the_start():
    assert call("reverse", name="banana", step_size=0.1, n_steps=50, seed=3)["error"] < 1e-10


def test_credit_chain_and_summary():
    chains = [call("credit_chain", method="nuts", n_draws=60, n_warmup=60, seed=k, gradient="numpy")["draws"]
              for k in range(2)]
    out = call("summarize", chains=chains)
    assert len(out["rows"]) == 49 and out["rows"][0]["label"] == "Intercept"


def test_funnel_chain_both_ways():
    for param in ("centred", "noncentred"):
        out = call("funnel_chain", param=param, seed=1, n_draws=100, n_warmup=100)
        assert len(out["x"]) == len(out["v"]) == len(out["divergent"]) == 100
    r = call("funnel_rhat", vs=[out["v"], out["v"][::-1]])
    assert np.isfinite(r["rhat"])

import base64
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def bridge():
    # loaded by path: other projects also have a package called `web`
    spec = importlib.util.spec_from_file_location("bridge28", ROOT / "web" / "bridge.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _bytes(s):
    return np.frombuffer(base64.b64decode(s), np.uint8)


@pytest.mark.parametrize("preset", ["still", "shear", "vortices", "taylor_green"])
def test_tank_presets(bridge, preset):
    r = json.loads(bridge.dispatch("tank_new", json.dumps({"n": 32, "preset": preset})))
    assert len(_bytes(r["img"])) == 32 * 32 * 3 and r["div"] < 1e-11


def test_tank_step_and_views(bridge):
    bridge.tank_new(32)
    r = bridge.tank_step(2, 0.01, [{"x": 0.5, "y": 0.5, "fx": 1, "fy": 0, "dye": 2}], "dye")
    img = _bytes(r["img"]).reshape(32, 32, 3)
    assert img[..., 2].max() > 100 and img[..., 0].max() == 0
    assert r["div"] < 1e-11 and r["energy"] > 0
    for view in ("vorticity", "speed"):
        r = bridge.tank_step(1, 0.01, [], view)
        assert len(_bytes(r["img"])) == 32 * 32
    bridge.tank_set(nu=0.001, scheme="linear", confinement=2.0)
    assert bridge._T["f"].scheme == "linear"


@pytest.mark.parametrize("shape", ["cylinder", "plate", "square", "airfoil"])
def test_tunnel_shapes(bridge, shape):
    info = bridge.tunnel_new(nx=96, ny=48, shape=shape, diameter=8, re=40)
    assert info["tau"] > 0.5
    assert bridge._W["lat"].solid.sum() > 10
    r = bridge.tunnel_step(8)
    assert len(_bytes(r["field"])) == 96 * 48 == len(_bytes(r["smoke"])) == len(_bytes(r["solid"]))


def test_tunnel_paint_and_reynolds(bridge):
    bridge.tunnel_new(nx=96, ny=48, shape="none", diameter=8)
    assert bridge._W["lat"].solid.sum() == 0
    r = bridge.tunnel_paint([[40, 24], [41, 25]], True, 3)
    assert r["solid"] > 20
    r = bridge.tunnel_paint([[40, 24], [41, 25]], False, 4)
    assert r["solid"] == 0
    t = bridge.tunnel_set_re(50)["tau"]
    assert abs(t - (3 * 0.1 * 8 / 50 + 0.5)) < 1e-12


def test_strouhal_from_a_sine(bridge):
    u, d = 0.1, 16
    period = 200.0
    probe = list(0.02 * np.sin(2 * np.pi * np.arange(3000) / period))
    assert abs(bridge._strouhal(probe, d, u) - d / (period * u)) < 1e-3
    assert bridge._strouhal([0.0] * 3000, d, u) is None


def test_metrics_file(bridge):
    m = bridge.metrics()
    assert {"projection", "poiseuille", "cavity", "cylinder"} <= set(m)

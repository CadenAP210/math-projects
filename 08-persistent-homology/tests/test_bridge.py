import json

import numpy as np

from web import bridge


def call(fn, **kw):
    return json.loads(bridge.dispatch(fn, json.dumps(kw)))


def test_analyse_shapes():
    r = call("analyse", shape="circle", n=50, sigma=0.03)
    assert len(r["points"]) == 50
    assert sum(1 for b in r["h0"] if b["death"] is None) == 1
    long = [b for b in r["h1"] if b["death"] - b["birth"] > 0.8]
    assert len(long) == 1 and len(long[0]["cycle"]) >= 3
    r = call("analyse", shape="eight", n=80, sigma=0.02)
    assert sum(1 for b in r["h1"] if b["death"] - b["birth"] > 0.5) == 2


def test_analyse_own_points():
    r = call("analyse", points=[[0, 0], [1, 0], [1, 1], [0, 1]])
    assert len(r["h1"]) == 1 and abs(r["h1"][0]["birth"] - 1) < 1e-12 and abs(r["h1"][0]["death"] - 2**0.5) < 1e-12
    assert call("analyse", points=[[0, 0]])["h1"] == []


def test_compare_respects_stability():
    r = call("compare", shape="eight", n=60, sigma=0.08)
    assert r["bottleneck"] <= r["bound"] + 1e-12


def test_spaces():
    for name, want in [("circle", [1, 1]), ("sphere", [1, 0, 1]), ("torus", [1, 2, 1]), ("klein", [1, 2, 1]), ("rp2", [1, 1, 1])]:
        assert call("space", name=name)["betti"] == want


def test_digit_and_lorenz_and_mapper():
    ring = [[round(10 + 6 * np.cos(t)), round(10 + 6 * np.sin(t))] for t in np.linspace(0, 2 * np.pi, 40, endpoint=False)]
    assert call("digit", pixels=ring)["loops"] == 1
    r = call("lorenz", tau=3, landmarks=160)
    top = sorted((b["death"] - b["birth"] for b in r["h1"]), reverse=True)
    assert top[1] > 2 * top[2]
    m = call("mapper", shape="eight", intervals=10)
    assert m["cycles"] == 2 and m["components"] == 1

import json

import numpy as np
import pytest

from web import bridge

PTS = np.random.default_rng(0).random((40, 2)).tolist()

CALLS = [
    ("warm", {}),
    ("window", {"points": PTS, "circles": True}),
    ("relax", {"points": PTS, "iterations": 2}),
    ("scatter", {"kind": "poisson", "n": 50}),
    ("kettner", {"size": 32}),
    ("trials", {"kind": "line", "count": 5}),
    ("flips", {"points": PTS}),
    ("terrain_shade", {}),
    ("terrain_mesh", {"vertices": 120}),
    ("terrain_mesh", {"vertices": 60}),
    ("blue_noise", {"kind": "lloyd", "n": 100, "iterations": 3}),
    ("stipple_start", {"n": 200}),
    ("stipple_step", {"iterations": 1}),
    ("cdt", {"fill": 30}),
]


@pytest.mark.parametrize("fn,args", CALLS)
def test_every_endpoint_answers_through_dispatch(fn, args):
    assert isinstance(json.loads(bridge.dispatch(fn, json.dumps(args))), dict)


def _area(xy):
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * (x @ np.roll(y, -1) - np.roll(x, -1) @ y)


def test_window_cells_tile_the_arch():
    r = bridge.window(points=PTS)
    assert len(r["cells"]) == 40 and r["V"] - r["E"] + r["F"] == 2
    total = sum(_area(np.array(flat).reshape(-1, 2)) for flat in r["cells"] if flat)
    assert abs(total - _area(np.array(bridge.arch()))) < 1e-3


def test_flips_end_at_delaunay():
    r = bridge.flips(points=PTS)
    assert r["same_as_bowyer_watson"] and r["min_angle"][-1] == r["delaunay_min_angle"]
    assert r["min_angle"][0] <= r["min_angle"][-1]


def test_terrain_shrinking_replays_the_same_mesh():
    big = bridge.terrain_mesh(vertices=300)
    small = bridge.terrain_mesh(vertices=150)
    again = bridge.terrain_mesh(vertices=300)
    assert small["vertices"] == 150 and big["rms"] == again["rms"] and small["rms"] > big["rms"]


def test_lancet_window_is_constrained_and_carved():
    r = bridge.cdt(fill=60)
    assert r["valid"] and r["missing_in_plain"] >= 0
    inside = np.array(r["inside"], bool)
    assert 0 < inside.sum() < len(inside)

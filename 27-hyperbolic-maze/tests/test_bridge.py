import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def bridge():
    # loaded by path: other projects also have a package called `web`
    spec = importlib.util.spec_from_file_location("bridge27", ROOT / "web" / "bridge.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_plane_game(bridge):
    r = json.loads(bridge.dispatch("new_game", json.dumps({"world": "plane", "rings": 4, "seed": 3})))
    g = r["geometry"]
    n = g["n"]
    assert n == 232 and len(r["doors"]) == n and r["to_goal"][r["goal"]] == 0
    assert g["layer"][r["goal"]] == 4 and r["shortest"] == r["to_goal"][0]
    nbr = np.array(g["nbr"]).reshape(n, 7)
    edge = np.array(g["nbr_edge"]).reshape(n, 7)
    doors = np.array(r["doors"])
    for t in range(n):
        for k in range(7):
            u = nbr[t, k]
            if u >= 0:
                assert (doors[t] >> k) & 1 == (doors[u] >> edge[t, k]) & 1
            else:
                assert not (doors[t] >> k) & 1


def test_loop_report(bridge):
    bridge.new_game("plane", 4, seed=1)
    T = bridge._S["T"]
    u, v = T.nbr[0, 0], T.nbr[0, 1]
    exits = [0, int(np.flatnonzero(T.nbr[u] == v)[0]), int(np.flatnonzero(T.nbr[v] == 0)[0])]
    r = bridge.loop_report(0, exits)
    assert abs(r["corners"]) == 1 and abs(abs(r["area"]) - np.pi / 7) < 1e-12
    assert r["gap"] < 1e-12 and r["agree"] < 1e-12
    assert abs(abs(np.degrees(r["turn"])) - 180 / 7) < 1e-9


@pytest.mark.parametrize("world,rooms", [("klein", 24), ("genus14", 156)])
def test_surface_game(bridge, world, rooms):
    r = bridge.new_game(world, seed=2)
    assert r["rooms"] == rooms and r["here"] == r["room"][0]
    # follow the hints: each step gets one door closer, and the goal is reached in `shortest` steps
    left = r["shortest"]
    view = r
    for _ in range(left):
        assert view["hint"] is not None and (view["doors"][0] >> view["hint"]) & 1
        before = view["to_goal_here"]
        view = bridge.surface_move(view["hint"])
        assert view["to_goal_here"] == before - 1
    assert view["here"] == r["goal"] and view["to_goal_here"] == 0


def test_triangle(bridge):
    r = bridge.triangle([[0.5, 0], [0, 0.6], [-0.4, -0.3]])
    assert abs(r["gauss_bonnet"] - r["integrated"]) < 1e-10 and sum(r["angles"]) < np.pi

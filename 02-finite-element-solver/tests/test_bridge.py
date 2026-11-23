import json

import numpy as np
import pytest

from web import bridge as B


def call(fn, **kw):
    return json.loads(B.dispatch(fn, json.dumps(kw)))


def test_triangle_endpoint_matches_hand_calculation():
    r = call("triangle", pts=[[0, 0], [1, 0], [0, 1]])
    assert np.allclose(r["K"], [[1, -0.5, -0.5], [-0.5, 0.5, 0], [-0.5, 0, 0.5]])
    assert r["area"] == pytest.approx(0.5)
    flipped = call("triangle", pts=[[0, 0], [0, 1], [1, 0]])
    assert flipped["area"] < 0
    assert np.allclose(flipped["signed"], -np.array(flipped["K"]))


def test_membrane_on_a_square_gives_the_torsion_constant():
    r = call("membrane", outer=[[0, 0], [1, 0], [1, 1], [0, 1]], h=0.05, refine=1)
    assert r["J"] == pytest.approx(0.1406, rel=0.01)  # Saint-Venant's value for a square bar
    assert r["max"] == pytest.approx(0.07367, rel=0.01)  # peak of −Δu = 1 on the unit square
    assert len(r["u"]) == len(r["nodes"])


def test_membrane_accepts_clockwise_outlines_and_holes():
    t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    outer = np.column_stack([0.5 + 0.4 * np.cos(-t), 0.5 + 0.4 * np.sin(-t)]).tolist()
    hole = np.column_stack([0.5 + 0.15 * np.cos(t), 0.5 + 0.15 * np.sin(t)]).tolist()
    r = call("membrane", outer=outer, holes=[hole], h=0.05)
    assert "error" not in r and min(r["u"]) >= -1e-12


def test_convergence_levels_are_independent_of_worker_state():
    B._cache.clear()
    r2 = call("convergence", level=2)
    assert r2["l2"] == pytest.approx(5.486e-3, rel=0.01)


def test_bracket_unit_loads_superpose():
    r = call("bracket", fillet=8.0, rounds=2)
    assert len(r["u"]) == 2 and len(r["stress"][0]) == len(r["nodes"])
    # Total reaction is carried by the bolts; check the tip moves the way it is pushed.
    nodes = np.array(r["nodes"])
    tip = np.argmin(np.hypot(nodes[:, 0] - 120, nodes[:, 1] - 108))
    assert r["u"][1][tip][1] > 0 and r["u"][0][tip][0] > 0


def test_lshape_steps_refine_and_reduce_the_error():
    a = call("lshape_reset")
    b = call("lshape_step")
    c = call("lshape_step")
    assert a["dofs"] < b["dofs"] < c["dofs"]
    assert c["h1"] < a["h1"]
    assert sum(c["marked"]) == c["marked_count"]

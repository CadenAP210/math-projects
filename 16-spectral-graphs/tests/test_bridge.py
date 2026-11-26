import json

import numpy as np
import pytest

from web import bridge

RING = [i for k in range(8) for i in (k, (k + 1) % 8)]

CALLS = [
    ("warm", {}),
    ("plate", {}),
    ("plate", {"normalized": False}),
    ("plate", {"n": 8, "edges": RING, "normalized": True}),
    ("plate", {"n": 3, "edges": [0, 1], "normalized": True}),
    ("plate", {"n": 1, "edges": [], "normalized": False}),
    ("pagerank", {"alpha": 0.85, "dangling": "teleport"}),
    ("pagerank", {"alpha": 0.95, "dangling": "leak"}),
    ("lanczos", {"name": "karate", "steps": 20}),
    ("blogs", {"tau": 0.0}),
    ("blogs", {"tau": 1.0}),
    ("cluster", {"name": "karate", "method": "njw", "k": 2}),
    ("cheeger", {"kind": "er", "n": 12, "seed": 3}),
    ("cheeger", {"kind": "sbm", "n": 12, "seed": 3}),
    ("cheeger", {"kind": "regular", "n": 12, "seed": 3}),
    ("search", {"query": "jaz"}),
    ("neighbourhood", {"article": "Jazz"}),
    ("neighbourhood", {"article": "No such article"}),
    ("karate_ppr", {"seed": 5, "walks": 300}),
]


@pytest.mark.parametrize("fn,args", CALLS)
def test_every_endpoint_answers_through_dispatch(fn, args):
    assert isinstance(json.loads(bridge.dispatch(fn, json.dumps(args))), dict)


def test_ring_mode_two_is_the_cosine():
    r = bridge.plate(n=8, edges=RING, normalized=True)
    assert r["values"][1] == pytest.approx(1 - np.cos(2 * np.pi / 8), abs=1e-5)


def test_karate_fiedler_split_matches_the_club_but_one():
    r = bridge.plate()
    assert len(r["wrong"]) <= 1


def test_pagerank_rate_tracks_lambda2():
    r = bridge.pagerank(alpha=0.85)
    assert abs(r["rate"] - r["lambda2"]) < 0.01
    assert r["mass"][-1] == pytest.approx(1, abs=1e-9)


def test_leak_loses_mass_and_slows_down():
    tele, leak = bridge.pagerank(alpha=0.85), bridge.pagerank(alpha=0.85, dangling="leak")
    assert leak["mass"][-1] < 1 - 1e-4
    assert leak["iterations"] > tele["iterations"]


def test_regularization_fixes_the_blogs():
    assert bridge.blogs(0.0)["accuracy"] < 0.6 < 0.9 < bridge.blogs(1.0)["accuracy"]


def test_cheeger_endpoint_respects_the_bounds():
    for seed in range(5):
        r = bridge.cheeger(seed=seed)
        assert r["lower"] - 1e-12 <= r["phi"] <= r["sweep"] + 1e-12 <= r["upper"] + 1e-12


def test_search_prefers_prefix_matches():
    names = bridge.search("jaz")["names"]
    assert names and names[0].lower().startswith("jaz")


def test_neighbourhood_beats_random_sets_and_stays_local():
    r = bridge.neighbourhood("Volcano")
    assert r["members"][0] == "Volcano"
    assert r["phi"] < r["random_phi"]
    assert r["work"] <= 1 / (0.15 * 1e-4)


def test_dispatch_turns_nan_into_null():
    assert bridge._clean({"a": [float("nan"), float("inf"), 2.0]}) == {"a": [None, None, 2.0]}

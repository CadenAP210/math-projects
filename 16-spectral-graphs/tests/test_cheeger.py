import itertools

import numpy as np

from spectral import cheeger as Ch
from spectral import cluster as C
from spectral import graph as G


def test_enumeration_is_exact():
    rng = np.random.default_rng(0)
    g = G.erdos_renyi(10, 0.4, rng)
    best = min(C.conductance(g, s) for r in range(1, 10) for s in itertools.combinations(range(10), r))
    assert np.isclose(Ch.exact_conductance(g)[0], best)


def test_bounds_hold_on_random_graphs():
    rng = np.random.default_rng(1)
    checked = 0
    while checked < 40:
        n = int(rng.integers(8, 15))
        g = G.erdos_renyi(n, float(rng.uniform(0.2, 0.6)), rng)
        if g.components().max() > 0:
            continue
        r = Ch.check(g)
        assert r["holds"] and r["sweep_within_upper"]
        checked += 1


def test_tight_cases():
    # Hypercube: φ = λ₂/2 exactly (the lower bound is tight). Path: φ is far below the upper bound for large n.
    r = Ch.check(G.hypercube(4))
    assert np.isclose(r["phi"], r["lower"])
    r = Ch.check(G.path(16))
    assert r["phi"] < r["upper"] / 3

import numpy as np

from spectral import graph as G
from spectral import ppr as R


def test_push_error_bound_and_work():
    g, _ = G.load("email")
    s = int(np.argmax(g.degree))
    exact, _ = R.ppr_power(g, s)
    for eps in (1e-3, 1e-5):
        p, info = R.ppr_push(g, s, eps=eps)
        err = exact - p
        assert np.all(err >= -1e-12) and np.all(err <= eps * g.degree + 1e-12)
        assert info["work"] <= 1 / ((1 - 0.85) * eps)


def test_symmetry_of_personalized_pagerank():
    g, _ = G.load("karate")
    pu, _ = R.ppr_power(g, 0)
    pv, _ = R.ppr_power(g, 33)
    assert np.isclose(g.degree[0] * pu[33], g.degree[33] * pv[0])


def test_monte_carlo_converges():
    g, _ = G.load("karate")
    exact, _ = R.ppr_power(g, 0)
    rng = np.random.default_rng(0)
    e1 = np.abs(R.ppr_monte_carlo(g, 0, 1000, rng=rng)[0] - exact).sum()
    e2 = np.abs(R.ppr_monte_carlo(g, 0, 100000, rng=rng)[0] - exact).sum()
    assert e2 < e1 / 4 and e2 < 0.03


def test_local_cluster_finds_the_political_side():
    g, info = G.load("polblogs")
    y = info["labels"]
    rng = np.random.default_rng(0)
    shares, phis = [], []
    for s in rng.choice(g.n, 10, replace=False):
        members, phi, _, _ = R.local_cluster(g, s, eps=1e-5)
        shares.append(np.mean(y[members] == y[s]))
        phis.append(phi)
        assert g.degree[members].sum() <= g.degree.sum() / 2
    # Most seeds pull in their own side; a few blogs link mostly across the aisle and land in the other one.
    assert np.median(shares) > 0.9 and np.median(phis) < 0.15

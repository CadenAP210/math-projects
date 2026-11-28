import pytest

from bluff.cfr import Solver
from bluff.game import KUHN, Game
from bluff import seqform


def test_kuhn_lp():
    v, info = seqform.solve_highs(KUHN)
    assert abs(v + 1 / 18) < 1e-12
    assert info["sequences"] == (13, 13)


@pytest.mark.parametrize("cards", [4, 5])
def test_own_ipm_agrees_with_highs(cards):
    g = Game(cards=cards)
    v, _ = seqform.solve_highs(g)
    w, info = seqform.solve_own_ipm(g)
    assert info["status"] == "optimal"
    assert abs(v - w) < 1e-8


@pytest.mark.parametrize("cards", [5, 7])
def test_cfr_value_agrees_with_lp(cards):
    g = Game(cards=cards)
    v, _ = seqform.solve_highs(g)
    s = Solver(g, "dcfr")
    s.iterate(1500)
    eps = s.exploitability()
    # at an ε-equilibrium the value can be off by at most the exploitability
    assert abs(s.value() - v) <= 2 * eps + 1e-9

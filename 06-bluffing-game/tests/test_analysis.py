import numpy as np
import pytest

from bluff import analysis as A
from bluff.cfr import Solver
from bluff.game import JACK, by_history


@pytest.fixture(scope="module")
def eq():
    s = Solver(JACK, "dcfr")
    s.iterate(1500)
    prof = s.average_profile()
    return s, prof, A.record(s, prof)


def test_action_ev_averages_back_to_the_card_value(eq):
    """At the root, mixing the actions' EVs by the strategy gives each card's whole-hand value, and averaging
    those over the 13 cards gives the game value."""
    s, prof, rec = eq
    root = s.root
    ev = A.action_ev(s, rec, root)[0]
    per_card = (ev * prof[root.id][0]).sum(axis=-1)
    assert abs(per_card.mean() - s.value(prof)) < 1e-12


def test_beliefs_are_distributions(eq):
    s, prof, rec = eq
    n = by_history(s.root)["bc/k"]
    b = A.opponent_cards(s, rec, n, 6, 2)
    assert abs(b.sum() - 1) < 1e-12 and b[2] == 0 and b[6] == 0


def test_mixed_hands_are_indifferent(eq):
    s, prof, rec = eq
    ind = A.indifference(s, prof, rec)
    assert ind["mixed_infosets"] > 500
    assert ind["max_gap"] < 0.05 and ind["mean_gap"] < 1e-3


def test_bluffing_follows_pot_odds(eq):
    s, prof, rec = eq
    rows = A.bluff_table(s, prof, rec)
    assert len(rows) == 10
    for r in rows:
        assert abs(r["bluff_share"] - r["bluff_theory"]) < 0.08
        assert 0 < r["bet_freq"] < 1


def test_styles(eq):
    s, prof, rec = eq
    station = A.style(s, prof, 1, "station")
    for n in s.nodes:
        if n.kind == "act" and n.player == 1:
            assert "f" not in n.actions or station[n.id][..., n.actions.index("f")].max() == 0
    # an honest player never bets a hand that loses to the calling range
    honest = A.style(s, prof, 0, "honest")
    for n in A.opening_bets(s):
        if n.player == 0:
            share = A.called_share(s, n, prof, rec)
            assert honest[n.id][..., n.actions.index("b")][share < 0.5].max() == 0
    # every habit loses chips to a best response, far more than to the equilibrium
    v = s.value(prof)
    for kind in ("station", "maniac", "honest", "scared"):
        p = A.style(s, prof, 1, kind)
        br, _ = s.best_response(0, p)
        assert br.sum() - v > s.value(p) - v + 0.05


def test_model_starts_at_equilibrium_and_learns(eq):
    s, prof, rec = eq
    m = A.Model(s, prof, prior=3)
    r = m.report(1)
    assert abs(r["equilibrium"] - r["fair"]) < 1e-9
    assert r["best_response"] - r["fair"] < 2 * s.exploitability(prof) + 1e-6
    node = by_history(s.root)["b"]
    for _ in range(40):
        for card in range(13):
            m.observe(node.id, 0, card, node.actions.index("f"))  # folds every card to a bet
    r = m.report(1)
    assert r["best_response"] - r["fair"] > 0.3

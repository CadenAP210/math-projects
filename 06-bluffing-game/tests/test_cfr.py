import numpy as np
import pytest

from bluff.cfr import Solver
from bluff.game import JACK, KUHN, Game, by_history


@pytest.mark.parametrize("variant", ["cfr", "cfr+", "dcfr"])
def test_kuhn_value_is_minus_one_eighteenth(variant):
    s = Solver(KUHN, variant)
    s.iterate(3000)
    assert abs(s.value() + 1 / 18) < 2e-3
    assert s.exploitability() < 6e-3


def test_kuhn_equilibrium_family():
    """Kuhn's equilibria: player 0 bets the jack with some α ∈ [0, 1/3], the king with 3α, never the queen;
    player 1 calls a bet with the queen 1/3 of the time and bluffs the jack after a check 1/3 of the time."""
    s = Solver(KUHN, "cfr+")
    s.iterate(5000)
    H = by_history(s.root)
    bet = s.average(H[""].id)[0, :, 1]
    assert 0 <= bet[0] <= 1 / 3 + 1e-3 and bet[1] < 1e-3 and abs(bet[2] - 3 * bet[0]) < 5e-3
    call = s.average(H["b"].id)[0, :, 1]
    assert abs(call[1] - 1 / 3) < 5e-3
    bluff = s.average(H["k"].id)[0, :, 1]
    assert abs(bluff[0] - 1 / 3) < 5e-3


def brute_value(game, profile, solver):
    """Player 0's expected chips by enumerating every deal and every path through the tree, one card pair at a
    time with plain probabilities: no ranges, no einsum."""
    n = game.cards
    total = 0.0
    jacks = range(n) if game.rounds == 2 else [None]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            for m in jacks:
                if m is not None and m in (i, j):
                    continue
                p_deal = 1 / (n * (n - 1)) / ((n - 2) if m is not None else 1)

                def go(node, prob):
                    if node.kind == "jack":
                        return go(node.children[0], prob)
                    if node.kind == "fold":
                        return prob * (-node.put[0] if node.player == 0 else node.put[1])
                    if node.kind == "showdown":
                        if game.rule == "high":
                            sign = np.sign(i - j)
                        else:
                            sign = np.sign(abs(j - m) - abs(i - m))
                        return prob * node.put[0] * sign
                    b = m if node.round == 1 else 0
                    card = i if node.player == 0 else j
                    s = profile[node.id][b, card]
                    return sum(go(c, prob * s[a]) for a, c in enumerate(node.children))

                total += go(solver.root, p_deal)
    return total


def test_range_walk_matches_brute_force():
    g = Game(cards=6)
    s = Solver(g, "cfr")
    s.iterate(7)  # some arbitrary, non-uniform strategies
    prof = s.current_profile()
    assert abs(s.value(prof) - brute_value(g, prof, s)) < 1e-12


def test_best_response_beats_every_pure_deviation_and_matches_brute_force():
    g = Game(cards=5)
    s = Solver(g, "cfr")
    s.iterate(5)
    prof = s.current_profile()
    v, br = s.best_response(0, prof)
    mixed = dict(prof)
    mixed.update({k: br[k] for k in br})
    assert abs(v.sum() - brute_value(g, mixed, s)) < 1e-12
    rng = np.random.default_rng(1)
    for _ in range(20):
        other = dict(prof)
        for k in br:
            x = rng.random(br[k].shape)
            other[k] = x / x.sum(axis=-1, keepdims=True)
        assert brute_value(g, other, s) <= v.sum() + 1e-12


@pytest.fixture(scope="module")
def solved():
    s = Solver(JACK, "dcfr")
    s.iterate(1500)
    return s


def test_jack_game_converges(solved):
    assert solved.exploitability() < 1e-4
    assert abs(solved.value() - (-0.137319)) < 1e-4


def test_mirror_symmetry(solved):
    """Distance to the jack doesn't care about direction: card c with jack m is the same hand as card 14 − c
    with jack 14 − m. Nothing in the code knows this. CFR's iterates stay exactly symmetric for a while, then
    rounding noise gets amplified at information sets where a hand is indifferent between actions (any mix
    there is an equilibrium), so the test checks what must hold: each card's value is symmetric, and the
    mirror image of the strategy is just as hard to exploit."""
    prof = solved.average_profile()
    v0, v1 = solved.walk(solved.root, solved.ones(), solved.ones(), prof)
    assert np.abs(v0 - v0[:, ::-1]).max() < 1e-4 and np.abs(v1 - v1[:, ::-1]).max() < 1e-4
    mirrored = {}
    for nid, a in prof.items():
        node = next(n for n in solved.nodes if n.id == nid)
        mirrored[nid] = a[:, ::-1] if node.round == 0 else a[::-1, ::-1]
    assert solved.exploitability(mirrored) < 2 * solved.exploitability(prof) + 1e-9


def test_cfr_plus_beats_vanilla():
    a, b = Solver(JACK, "cfr"), Solver(JACK, "cfr+")
    a.iterate(200)
    b.iterate(200)
    assert b.exploitability() < a.exploitability() / 5

import numpy as np

from bluff.game import JACK, KUHN, Game, build, by_history, nodes


def test_kuhn_tree_has_the_textbook_shape():
    H = by_history(build(KUHN))
    terminals = sorted(h for h, n in H.items() if n.kind in ("fold", "showdown"))
    assert terminals == ["bc", "bf", "kbc", "kbf", "kk"]
    assert H["kbc"].put == (2, 2) and H["bf"].put == (2, 1)


def test_jack_game_tree():
    root = build(JACK)
    ns = nodes(root)
    H = by_history(root)
    # 9 ways a round of limit betting with one raise can go, 5 of them reach the jack
    first = [h for h, n in H.items() if "/" not in h and n.kind in ("fold", "jack")]
    assert len(first) == 9 and sum(H[h].kind == "jack" for h in first) == 5
    assert sum(n.kind == "act" for n in ns) == 6 + 5 * 6
    assert H["bbc/bbc"].put == (1 + 4 + 8, 1 + 4 + 8)
    assert H["kk/kbf"].player == 0 and H["kk/kbf"].put == (1, 5)


def test_showdown_closest_to_the_jack():
    W = JACK.showdown()
    # jack 7 (index 6): 6 beats 9, 5 and 9 split, 3 loses to 10
    assert W[6, 5, 8] == 1 and W[6, 4, 8] == 0 and W[6, 2, 9] == -1
    assert np.allclose(W, -W.transpose(0, 2, 1))
    # every impossible deal is zero
    assert W[6, 6, 3] == 0 and W[6, 3, 3] == 0


def test_chance_weights_sum_to_one():
    V = JACK.valid()
    assert np.isclose(V.sum() * JACK.chance_weight(1), 1.0)
    assert np.isclose(JACK.first_round_valid().sum() * JACK.chance_weight(0), 1.0)
    assert np.isclose(KUHN.valid().sum() * KUHN.chance_weight(0), 1.0)

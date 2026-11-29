import numpy as np
import pytest

from hyper import maze as Z
from hyper.surface import KNOWN, Surface, find_generators
from hyper.tiling import build


@pytest.mark.parametrize("p,genus,rooms", [(7, 3, 24), (13, 14, 156)])
def test_hurwitz_surfaces(p, genus, rooms):
    S = Surface(p)
    e = S.euler()
    assert e["genus"] == genus and e["F"] == rooms and e["corner_degrees"] == [3]
    assert S.order == p * (p * p - 1) // 2 == 84 * (genus - 1)


def test_known_generators_are_found_again():
    assert find_generators(7) == KNOWN[7]


def test_lift_is_a_homomorphism():
    S = Surface(13)
    T = build(7, 3, 5)
    el = S.lift(T, 17)
    for t in range(T.n):
        for k in range(7):
            u = T.nbr[t, k]
            if u >= 0:
                assert S.step(el[t], k) == S.Rak[T.nbr_edge[t, k], el[u]]


def test_view_is_consistent():
    S = Surface(7)
    g = Z.Graph(S.nbr, S.nbr_edge)
    doors = Z.wilson(g, np.random.default_rng(0))
    T = build(7, 3, 4)
    room, open_ = S.view(T, 5, doors)
    shift = S.shift[S.lift(T, 5)]
    assert len(set(room)) == 24  # every room of the Klein quartic shows up within 4 layers
    for t in range(T.n):
        for k in range(7):
            u = T.nbr[t, k]
            if u >= 0:
                # the tile across edge k is the room the surface says is across that edge
                assert room[u] == S.nbr[room[t], (k + shift[t]) % 7]
                assert open_[t, k] == open_[u, T.nbr_edge[t, k]]

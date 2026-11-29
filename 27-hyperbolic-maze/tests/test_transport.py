import numpy as np

from hyper import transport as tr
from hyper.analysis import holonomy_trials
from hyper.tiling import build, corner_ids


def test_compass_turns_by_the_enclosed_area():
    h = holonomy_trials(300, rings=5, rng=np.random.default_rng(4))
    wrap = lambda x: np.abs(np.angle(np.exp(1j * x)))  # noqa: E731
    assert wrap(h[:, 1] - h[:, 2]).max() < 1e-10  # bookkeeping rule == composed Möbius maps
    assert wrap(h[:, 1] + h[:, 3]).max() < 1e-10  # turn == -area (curvature -1)
    assert (h[:, 4] != 0).sum() > 50  # plenty of loops really enclose something


def test_around_one_corner():
    T = build(7, 3, 3)
    _, pos = corner_ids(T)
    # three tiles share corner 0 of tile 0: tile 0 and its neighbours across edges 0 and 1
    u, v = T.nbr[0, 0], T.nbr[0, 1]
    k_uv = int(np.flatnonzero(T.nbr[u] == v)[0])
    k_v0 = int(np.flatnonzero(T.nbr[v] == 0)[0])
    t, nu, comp = tr.carry(T, 0, [0, k_uv, k_v0])
    assert t == 0
    area, wn = tr.enclosed_area(T, [0, u, v, 0], pos)
    assert abs(abs(area) - np.pi / 7) < 1e-12 and abs(wn).sum() == 1
    assert abs(np.angle(np.exp(1j * (nu + area)))) < 1e-12
    # there and back again encloses nothing and turns nothing
    t, nu, comp = tr.carry(T, 0, [3, T.nbr_edge[0, 3]])
    assert t == 0 and abs(np.angle(np.exp(1j * nu))) < 1e-12

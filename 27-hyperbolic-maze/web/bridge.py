"""What the page calls. Python builds the tiling and the maze, moves the walker on closed surfaces, and checks
every loop the walker closes; the page only draws."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hyper import maze as Z
from hyper import mobius as mb
from hyper import transport as tr
from hyper.surface import Surface
from hyper.tiling import build, corner_ids

ROOT = Path(__file__).resolve().parents[1]
WORLDS = {"klein": 7, "genus14": 13, "genus146": 29}
VIEW_LAYERS = 6

_cache: dict = {}
_S: dict = {}


def _tiling(layers):
    key = ("T", layers)
    if key not in _cache:
        T = build(7, 3, layers)
        ids, pos = corner_ids(T)
        _cache[key] = (T, ids, pos)
    return _cache[key]


def _surface(p):
    key = ("S", p)
    if key not in _cache:
        _cache[key] = Surface(p)
    return _cache[key]


def metrics():
    return json.loads((ROOT / "data/web/metrics.json").read_text())


def _geometry(T, ids, pos):
    return {"n": int(T.n), "a": np.column_stack([T.a.real, T.a.imag]).ravel().tolist(),
            "b": np.column_stack([T.b.real, T.b.imag]).ravel().tolist(),
            "nbr": T.nbr.ravel().tolist(), "nbr_edge": T.nbr_edge.ravel().tolist(), "layer": T.layer.tolist(),
            "r_in": float(T.r_in), "r_out": float(T.r_out), "layers": int(T.layers)}


def _mask(doors):
    return (doors * (1 << np.arange(7))).sum(axis=1).astype(int).tolist()


def _pick_goal(dist, candidates, rng):
    """A goal among the candidates, from the far half by walking distance, so it is never a stroll."""
    c = np.asarray(candidates)
    d = dist[c]
    far = c[d >= np.median(d)]
    return int(rng.choice(far))


def new_game(world="plane", rings=5, algorithm="wilson", loops=0.06, seed=None):
    rng = np.random.default_rng(seed)
    make = Z.ALGORITHMS[algorithm]
    if world == "plane":
        T, ids, pos = _tiling(int(rings))
        g = Z.Graph(T.nbr, T.nbr_edge)
        doors = make(g, rng)
        Z.add_loops(g, doors, float(loops), rng)
        dist0, _ = Z.distances(g, doors, 0)
        goal = _pick_goal(dist0, np.flatnonzero(T.layer == T.layers), rng)
        to_goal, _ = Z.distances(g, doors, goal)
        _S.clear()
        _S.update(world=world, T=T, pos=pos, doors=doors, goal=goal, to_goal=to_goal)
        out = {"world": world, "geometry": _geometry(T, ids, pos), "doors": _mask(doors), "goal": goal,
               "to_goal": to_goal.tolist(), "shortest": int(to_goal[0]), "rooms": int(T.n)}
        return out
    p = WORLDS[world]
    S = _surface(p)
    T, ids, pos = _tiling(VIEW_LAYERS)
    g = Z.Graph(S.nbr, S.nbr_edge)
    doors = make(g, rng)
    Z.add_loops(g, doors, float(loops), rng)
    start_room = int(S.room[0])
    dist0, _ = Z.distances(g, doors, start_room)
    goal = _pick_goal(dist0, np.arange(S.rooms), rng)
    to_goal, _ = Z.distances(g, doors, goal)
    _S.clear()
    _S.update(world=world, S=S, T=T, doors=doors, goal=goal, to_goal=to_goal, g=0)
    e = S.euler()
    out = {"world": world, "geometry": _geometry(T, ids, pos), "goal": goal, "shortest": int(to_goal[start_room]),
           "rooms": int(S.rooms), "genus": e["genus"], "symmetries": int(S.order), "p": p}
    out.update(_view())
    return out


def _view():
    S, T, doors = _S["S"], _S["T"], _S["doors"]
    room, open_ = S.view(T, _S["g"], doors)
    here = int(room[0])
    return {"room": room.tolist(), "doors": _mask(open_), "here": here, "to_goal_here": int(_S["to_goal"][here]),
            "hint": _hint(room, open_)}


def _hint(room, open_):
    """Which door of the room you are in leads one step closer to the goal."""
    d = _S["to_goal"]
    T = _S["T"]
    best = None
    for k in range(7):
        if open_[0, k] and d[room[T.nbr[0, k]]] < d[room[0]]:
            best = k
            break
    return best


def surface_move(k):
    """Step through edge k of the room you are in (in its frame). The view is redrawn around the new room."""
    _S["g"] = _S["S"].step(_S["g"], int(k))
    return _view()


def loop_report(start, exits):
    """The walker closed a loop: how far the compass turned, worked out two ways, and the area inside."""
    T, pos = _S["T"], _S["pos"]
    tiles = [int(start)]
    for k in exits:
        tiles.append(int(T.nbr[tiles[-1], int(k)]))
    assert tiles[-1] == tiles[0]
    _, rule, composed = tr.carry(T, int(start), [int(k) for k in exits])
    area, wn = tr.enclosed_area(T, tiles, pos)
    turn = float(np.angle(np.exp(1j * rule)))  # needle started at 0 in the start tile's frame
    return {"doors": len(exits), "corners": int(wn.sum()), "corners_abs": int(np.abs(wn).sum()),
            "area": float(area), "turn": turn, "composed": float(np.angle(np.exp(1j * composed))),
            "gap": float(abs(np.angle(np.exp(1j * (rule + area))))),
            "agree": float(abs(np.angle(np.exp(1j * (rule - composed)))))}


def triangle(points):
    """Angles and area of the geodesic triangle with these corners (disk coordinates)."""
    z = np.array([complex(x, y) for x, y in points])
    ang = [float(mb.angle_at(z[i], z[(i + 1) % 3], z[(i + 2) % 3])) for i in range(3)]
    side = [float(mb.distance(z[(i + 1) % 3], z[(i + 2) % 3])) for i in range(3)]
    c = mb.from_klein(mb.to_klein(z).mean())
    w = mb.apply(mb.moving(-c), z)
    if np.imag(np.conj(w[1] - w[0]) * (w[2] - w[0])) < 0:
        w = w[[0, 2, 1]]
    return {"angles": ang, "sides": side, "gauss_bonnet": float(np.pi - sum(ang)), "integrated": float(mb.polygon_area(w))}


def dispatch(fn: str, args: str):
    kw = json.loads(args) if args else {}
    return json.dumps(globals()[fn](**kw), allow_nan=False)

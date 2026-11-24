import math

import numpy as np
import pytest

from helpers import at, key_west, town
from route import search
from route.graph import build, from_dict, strongly_connected, to_dict
from route.osm import EARTH_RADIUS, MPH, haversine, parse_speed, segments


def trip(el, a, b, profile="car"):
    g = build(segments(el, profile))
    r = search.route(g, at(g, *a), at(g, *b))
    return g, r


def test_haversine_one_degree_of_latitude():
    assert haversine(0.0, 0.0, 1.0, 0.0) == pytest.approx(EARTH_RADIUS * math.pi / 180)
    assert haversine(24.5, -81.8, 24.5, -81.8) == 0


def test_speed_tags():
    assert parse_speed("25 mph") == pytest.approx(25 * MPH)
    assert parse_speed("50") == pytest.approx(50 / 3.6)
    assert parse_speed("signals") is None


def test_oneway_and_reverse_oneway():
    ways = [(1, [(0, 0), (0, 1), (0, 2)], {"oneway": "yes"}),
            (2, [(0, 2), (1, 2), (1, 1), (1, 0), (0, 0)], {}),
            (3, [(1, 0), (2, 0), (2, 1), (1, 1)], {"oneway": "-1"})]
    g = build(segments(town(ways), "car"))
    a, b = at(g, 0, 0), at(g, 0, 2)
    there, back = search.route(g, a, b), search.route(g, b, a)
    assert len(there.path) == 1                       # straight along the one-way street
    assert len(back.path) == 3                        # round the block, split where way 3 joins
    # way 3 may only be driven from (1, 1) round to (1, 0)
    assert any(g.tail[s] == at(g, 1, 1) and g.head[s] == at(g, 1, 0) and g.name[s] == "" for s in range(g.n))
    assert not any(g.tail[s] == at(g, 1, 0) and g.head[s] == at(g, 1, 1) and len(g.geometry[s]) == 4 for s in range(g.n))


def test_roundabout_is_one_way_and_walkers_ignore_oneways():
    ring = [(1, [(1, 1), (1, 2), (2, 2), (2, 1), (1, 1)], {"junction": "roundabout"})]
    spokes = [(2, [(0, 1), (1, 1)], {}), (3, [(1, 2), (1, 3)], {}), (4, [(2, 2), (3, 2)], {}), (5, [(2, 1), (2, 0)], {})]
    car = build(segments(town(ring + spokes), "car"), largest_component=False)
    walk = build(segments(town(ring + spokes), "walk"), largest_component=False)
    on_ring = lambda g: sum(1 for s in range(g.n) if g.name[s] == "" and len(g.geometry[s]) == 2 and  # noqa: E731
                            {int(g.tail[s]), int(g.head[s])} <= {at(g, 1, 1), at(g, 1, 2), at(g, 2, 2), at(g, 2, 1)})
    assert on_ring(car) == 4 and on_ring(walk) == 8


def test_no_left_turn_forces_a_detour():
    # Main street along row 1; a side street up column 1. Banning the turn from the main street onto the side
    # street makes the car go round the block.
    ways = [(1, [(1, 0), (1, 1)], {}), (2, [(1, 1), (1, 2)], {}), (3, [(1, 1), (0, 1)], {}),
            (4, [(1, 2), (0, 2), (0, 1)], {})]
    free = trip(town(ways), (1, 0), (0, 1))[1]
    g, banned = trip(town(ways, [("no_left_turn", 1, (1, 1), 3)]), (1, 0), (0, 1))
    assert len(free.path) == 2
    assert len(banned.path) == 3 and banned.cost > free.cost
    assert g.restricted_turns == 1
    # Walkers don't obey turn restrictions.
    assert len(trip(town(ways, [("no_left_turn", 1, (1, 1), 3)]), (1, 0), (0, 1), "walk")[1].path) == 2


def test_only_straight_on():
    ways = [(1, [(1, 0), (1, 1)], {}), (2, [(1, 1), (1, 2), (0, 2)], {}), (3, [(1, 1), (0, 1)], {}),
            (4, [(0, 2), (0, 1)], {})]
    _, r = trip(town(ways, [("only_straight_on", 1, (1, 1), 2)]), (1, 0), (0, 1))
    assert len(r.path) == 3


def test_via_way_u_turn_ban_on_a_divided_road():
    # Two carriageways (rows 0 and 2, opposite directions) joined by a median crossing (way 5) and, further
    # on, by a second crossing (way 6). "No U-turn from the eastbound carriageway via crossing 5 onto the
    # westbound one" must push the U-turn to crossing 6, though the crossing itself stays usable.
    ways = [(1, [(0, 0), (0, 1), (0, 2), (0, 3)], {"oneway": "yes"}),
            (2, [(2, 3), (2, 2), (2, 1), (2, 0)], {"oneway": "yes"}),
            (5, [(0, 1), (1, 1), (2, 1)], {"oneway": "yes"}),
            (6, [(0, 2), (1, 2), (2, 2)], {"oneway": "yes"}),
            (7, [(0, 3), (3, 3), (2, 3)], {"oneway": "yes"}),
            (8, [(2, 0), (3, 0), (3, 1)], {}),
            (9, [(2, 0), (1, 0), (0, 0)], {"oneway": "yes"})]
    el = town(ways)
    free = trip(el, (0, 0), (2, 0))[1]
    g, banned = trip(town(ways, [("no_u_turn", 1, [5], 2)]), (0, 0), (2, 0))
    assert g.banned_sequences >= 1
    assert banned.cost > free.cost
    names = [g.geometry[s][0] for s in banned.path]
    assert len(banned.path) > len(free.path)
    # The crossing still works for a trip that ends on it.
    assert search.route(g, at(g, 0, 0), at(g, 2, 1)).found
    # And every algorithm agrees on the split graph.
    from route.ch import ContractionHierarchy
    ch = ContractionHierarchy(g)
    for m in ("astar", "bidirectional", "ch"):
        assert search.route(g, at(g, 0, 0), at(g, 2, 0), m, ch=ch).cost == pytest.approx(banned.cost)
    assert names


def test_u_turns_only_at_dead_ends():
    ways = [(1, [(0, 0), (0, 1), (0, 2)], {}), (2, [(0, 1), (1, 1)], {})]
    g = build(segments(town(ways), "car"))
    for e in range(g.n):
        heads = [f for f, _ in g.out_arcs(e)]
        if g.twin[e] in heads:
            assert len(heads) == 1  # turning round is the only way out


def test_largest_strongly_connected_component():
    arcs = [(0, 1, 1), (1, 2, 1), (2, 0, 1), (2, 3, 1), (4, 4, 1)]
    comp = strongly_connected(5, arcs)
    assert comp[0] == comp[1] == comp[2] == 0
    assert comp[3] != 0 and comp[4] != 0


def test_key_west_graph_is_strongly_connected_and_round_trips():
    g = key_west()
    assert g.n > 4000 and g.restricted_turns > 0
    reach = search.one_to_all(g, g.sources(int(g._usable[0])))
    assert all(np.isfinite(reach))
    h = from_dict(to_dict(g))
    assert h.n == g.n and h.m == g.m
    a, b = int(g._usable[10]), int(g._usable[-10])
    assert search.route(h, a, b).cost == pytest.approx(search.route(g, a, b).cost, abs=0.01)


def test_profiles_differ_on_real_data():
    car, bike, walk = key_west("car"), key_west("bike"), key_west("walk")
    assert car.n < bike.n < walk.n
    assert car.vmax > bike.vmax > walk.vmax

"""Tiny synthetic OpenStreetMap extracts, and the real Key West graph shared between tests."""

import functools
import os
import random

from route.graph import build
from route.osm import load, segments

HERE = os.path.dirname(__file__)
KEY_WEST = os.path.join(HERE, "..", "data", "raw", "keywest.json")
SPACING = 0.001  # degrees between grid nodes, about 100 m


def town(ways, restrictions=(), rows=4, cols=4):
    """Overpass-style elements on a grid of nodes; node (r, c) has id 1 + r * cols + c.

    ways: list of (way id, [(r, c), ...], tags). restrictions: (kind, from way, via node (r, c) or
    [via way ids], to way)."""
    nid = lambda rc: 1 + rc[0] * cols + rc[1]  # noqa: E731
    el = [{"type": "node", "id": nid((r, c)), "lat": 24.55 + r * SPACING, "lon": -81.80 + c * SPACING}
          for r in range(rows) for c in range(cols)]
    for wid, pts, tags in ways:
        el.append({"type": "way", "id": wid, "nodes": [nid(p) for p in pts], "tags": {"highway": "residential", **tags}})
    for k, (kind, fr, via, to) in enumerate(restrictions):
        if isinstance(via, tuple):
            vias = [{"type": "node", "ref": nid(via), "role": "via"}]
        else:
            vias = [{"type": "way", "ref": v, "role": "via"} for v in via]
        el.append({"type": "relation", "id": 9000 + k, "tags": {"type": "restriction", "restriction": kind},
                   "members": [{"type": "way", "ref": fr, "role": "from"}, *vias, {"type": "way", "ref": to, "role": "to"}]})
    return el


def node_index(g, lat, lon):
    import numpy as np

    return int(np.argmin((g.lat - lat) ** 2 + (g.lon - lon) ** 2))


def at(g, r, c):
    return node_index(g, 24.55 + r * SPACING, -81.80 + c * SPACING)


@functools.lru_cache(maxsize=None)
def key_west(profile="car"):
    return build(segments(load(KEY_WEST), profile))


@functools.lru_cache(maxsize=None)
def key_west_ch():
    from route.ch import ContractionHierarchy

    return ContractionHierarchy(key_west())


def random_pairs(g, k, seed=0):
    rng = random.Random(seed)
    nodes = list(g._usable)
    return [(rng.choice(nodes), rng.choice(nodes)) for _ in range(k)]

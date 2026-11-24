"""OpenStreetMap ways to directed road segments, per travel profile.

The input is Overpass JSON (nodes, ways, and turn-restriction relations). A way is split at every node that
another accepted way also uses, so each segment runs from one intersection (or dead end) to the next and keeps
its full polyline for drawing. Each direction a profile may travel becomes one directed edge.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field

EARTH_RADIUS = 6_371_008.8  # metres, the IUGG mean radius; heuristics and lengths must use the same one
MPH = 0.44704

CAR_ROADS = {
    "motorway": 65, "trunk": 45, "primary": 40, "secondary": 35, "tertiary": 30, "unclassified": 25,
    "residential": 25, "living_street": 15, "service": 15, "motorway_link": 45, "trunk_link": 35,
    "primary_link": 30, "secondary_link": 30, "tertiary_link": 25,
}  # default speeds in mph where a way has no maxspeed tag
CAR_SERVICE_EXCLUDED = {"parking_aisle", "driveway", "drive-through", "emergency_access"}
BIKE_ROADS = {
    "primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "service", "cycleway",
    "path", "track", "primary_link", "secondary_link", "tertiary_link", "trunk", "trunk_link", "pedestrian",
    "footway",
}
WALK_ROADS = {
    "primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "service", "cycleway",
    "path", "track", "footway", "pedestrian", "steps", "primary_link", "secondary_link", "tertiary_link", "trunk",
    "trunk_link",
}
BIKE_SPEED = 15 / 3.6
BIKE_SLOW = 8 / 3.6  # footways where cycling is merely tolerated, and pedestrian plazas
WALK_SPEED = 5 / 3.6
STEPS_SPEED = 2 / 3.6
NO = {"no", "private"}
YES = {"yes", "designated", "permissive", "destination", "customers", "delivery"}


def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres. Works elementwise on NumPy arrays too."""
    try:
        import numpy as np

        if any(isinstance(x, np.ndarray) for x in (lat1, lon1, lat2, lon2)):
            p1, p2 = np.radians(lat1), np.radians(lat2)
            dp, dl = p2 - p1, np.radians(lon2) - np.radians(lon1)
            a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
            return 2 * EARTH_RADIUS * np.arcsin(np.sqrt(np.minimum(a, 1.0)))
    except ImportError:  # pragma: no cover
        pass
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS * math.asin(math.sqrt(min(a, 1.0)))


def parse_speed(tag):
    """A maxspeed tag in m/s, or None. Bare numbers are km/h, as OSM specifies."""
    if not tag:
        return None
    m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(mph|km/h|kmh|kph)?\s*$", tag)
    if not m:
        return None
    v = float(m.group(1))
    return v * MPH if m.group(2) == "mph" else v / 3.6


def _allowed(tags, mode_keys):
    """Combine the general access tag with mode-specific ones; the most specific tag present wins."""
    verdict = None
    for key in ("access", *mode_keys):
        if key in tags:
            verdict = tags[key] not in NO
    return verdict


@dataclass
class Profile:
    name: str

    def speed(self, tags):
        """Speed in m/s for a way this profile may use, or None if it may not."""
        raise NotImplementedError

    def directions(self, tags):
        """(forward allowed, backward allowed)."""
        raise NotImplementedError


class Car(Profile):
    def __init__(self):
        super().__init__("car")

    def speed(self, tags):
        hw = tags.get("highway")
        if hw not in CAR_ROADS or tags.get("area") == "yes":
            return None
        if hw == "service" and tags.get("service") in CAR_SERVICE_EXCLUDED:
            return None
        if _allowed(tags, ("vehicle", "motor_vehicle", "motorcar")) is False:
            return None
        return parse_speed(tags.get("maxspeed")) or CAR_ROADS[hw] * MPH

    def directions(self, tags):
        ow = tags.get("oneway")
        if ow in ("yes", "true", "1"):
            return True, False
        if ow in ("-1", "reverse"):
            return False, True
        if ow == "no":
            return True, True
        if tags.get("junction") in ("roundabout", "circular") or tags.get("highway") == "motorway":
            return True, False
        return True, True


class Bike(Profile):
    def __init__(self):
        super().__init__("bike")

    def speed(self, tags):
        hw = tags.get("highway")
        if hw not in BIKE_ROADS or tags.get("area") == "yes":
            return None
        verdict = _allowed(tags, ("vehicle", "bicycle"))
        if verdict is False:
            return None
        if hw == "service" and tags.get("service") in CAR_SERVICE_EXCLUDED:
            return None
        if hw in ("footway", "pedestrian"):
            return BIKE_SPEED if tags.get("bicycle") in YES else (BIKE_SLOW if hw == "pedestrian" else None)
        if hw in ("trunk", "trunk_link") and tags.get("bicycle") not in YES:
            return None
        return BIKE_SPEED

    def directions(self, tags):
        if tags.get("oneway:bicycle") == "no" or "opposite" in tags.get("cycleway", ""):
            return True, True
        return Car.directions(self, tags)


class Walk(Profile):
    def __init__(self):
        super().__init__("walk")

    def speed(self, tags):
        hw = tags.get("highway")
        if hw not in WALK_ROADS or tags.get("area") == "yes":
            return None
        # Sidewalks and crossings are drawn as separate ways in Key West, doubling the network beside every
        # street. A walker is routed along the street's centre line instead, which the street already gives.
        if hw == "footway" and tags.get("footway") in ("sidewalk", "crossing"):
            return None
        if hw == "service" and tags.get("service") in CAR_SERVICE_EXCLUDED:
            return None
        if _allowed(tags, ("foot",)) is False:
            return None
        if hw in ("trunk", "trunk_link") and tags.get("foot") not in YES and tags.get("sidewalk") in (None, "no", "none"):
            return None
        return STEPS_SPEED if hw == "steps" else WALK_SPEED

    def directions(self, tags):
        return True, True


PROFILES = {"car": Car, "bike": Bike, "walk": Walk}


@dataclass
class Segments:
    """Directed edges of one profile, before any graph is built.

    Arrays are plain lists, indexed by edge: tail and head are OSM node ids, geometry is the list of
    (lat, lon) points from tail to head, and twin[e] is the edge that runs along the same segment the other
    way (or -1).
    """

    profile: str
    coords: dict  # node id -> (lat, lon)
    tail: list = field(default_factory=list)
    head: list = field(default_factory=list)
    length: list = field(default_factory=list)
    time: list = field(default_factory=list)
    way: list = field(default_factory=list)
    name: list = field(default_factory=list)
    highway: list = field(default_factory=list)
    bridge: list = field(default_factory=list)  # on a bridge or causeway deck, above the ground model
    geometry: list = field(default_factory=list)
    twin: list = field(default_factory=list)
    restrictions: list = field(default_factory=list)  # (kind, from way, "node" or "way", via ids, to way)
    skipped_restrictions: int = 0


def load(path):
    with open(path) as f:
        return json.load(f)["elements"]


def segments(elements, profile="car"):
    prof = PROFILES[profile]()
    coords = {e["id"]: (e["lat"], e["lon"]) for e in elements if e["type"] == "node"}
    ways = []
    for e in elements:
        if e["type"] != "way":
            continue
        tags = e.get("tags", {})
        v = prof.speed(tags)
        if v is None:
            continue
        nodes = [n for n in e["nodes"] if n in coords]
        if len(nodes) < 2:
            continue
        ways.append((e["id"], tags, v, prof.directions(tags), nodes))

    # A node is an intersection if accepted ways touch it more than once (crossings, and loops back onto
    # themselves) or if it ends a way.
    uses = {}
    for _, _, _, _, nodes in ways:
        for n in nodes:
            uses[n] = uses.get(n, 0) + 1
        uses[nodes[0]] = uses.get(nodes[0], 0) + 1
        uses[nodes[-1]] = uses.get(nodes[-1], 0) + 1

    s = Segments(profile, coords)
    for wid, tags, v, (fwd, bwd), nodes in ways:
        if not (fwd or bwd):
            continue
        start = 0
        for i in range(1, len(nodes)):
            if uses[nodes[i]] < 2 and i < len(nodes) - 1:
                continue
            piece = nodes[start : i + 1]
            start = i
            if piece[0] == piece[-1] and len(piece) <= 2:
                continue
            pts = [coords[n] for n in piece]
            length = sum(haversine(*pts[k], *pts[k + 1]) for k in range(len(pts) - 1))
            if length <= 0:
                continue
            made = []
            for forward, ok in ((True, fwd), (False, bwd)):
                if not ok:
                    continue
                made.append(len(s.tail))
                s.tail.append(piece[0] if forward else piece[-1])
                s.head.append(piece[-1] if forward else piece[0])
                s.length.append(length)
                s.time.append(length / v)
                s.way.append(wid)
                s.name.append(tags.get("name") or tags.get("ref") or "")
                s.highway.append(tags.get("highway"))
                s.bridge.append(tags.get("bridge", "no") not in ("no",) or tags.get("layer", "0") not in ("0", "-1", "-2"))
                s.geometry.append(pts if forward else pts[::-1])
                s.twin.append(-1)
            if len(made) == 2:
                s.twin[made[0]], s.twin[made[1]] = made[1], made[0]

    if profile != "walk":
        for e in elements:
            if e["type"] != "relation" or e.get("tags", {}).get("type") != "restriction":
                continue
            tags = e["tags"]
            kind = tags.get("restriction") or tags.get(f"restriction:{'motorcar' if profile == 'car' else 'bicycle'}")
            if not kind or (profile == "bike" and "bicycle" in tags.get("except", "")):
                continue
            roles = {}
            for m in e.get("members", []):
                roles.setdefault(m["role"], []).append(m)
            fr, via, to = roles.get("from", []), roles.get("via", []), roles.get("to", [])
            if len(fr) == 1 and len(to) == 1 and len(via) == 1 and via[0]["type"] == "node":
                s.restrictions.append((kind, fr[0]["ref"], "node", (via[0]["ref"],), to[0]["ref"]))
            elif len(fr) == 1 and len(to) == 1 and via and all(v["type"] == "way" for v in via):
                s.restrictions.append((kind, fr[0]["ref"], "way", tuple(v["ref"] for v in via), to[0]["ref"]))
            else:
                s.skipped_restrictions += 1  # malformed: missing members, or a relation as the via
    return s

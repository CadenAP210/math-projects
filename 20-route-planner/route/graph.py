"""The edge-based routing graph.

A vertex of this graph is a directed road segment (an OSM edge), and an arc e -> f is a permitted turn from
segment e onto segment f at the intersection where e ends. Its weight is the time to drive f, plus a penalty
for turning round. The distance label of a vertex is therefore the arrival time at the end of its segment.

Working on segments instead of intersections is what makes turn restrictions exact: "no left turn from A onto
B" is just a missing arc, and every algorithm built on top (Dijkstra, A*, bidirectional search, contraction
hierarchies) respects it without knowing it exists. U-turns are only allowed at dead ends.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .osm import Segments, haversine

UTURN_PENALTY = 20.0  # seconds to turn a car round at a dead end


@dataclass
class Graph:
    lat: np.ndarray  # per intersection
    lon: np.ndarray
    osm_id: np.ndarray
    tail: np.ndarray  # per state (directed segment): intersection indices
    head: np.ndarray
    time: np.ndarray
    length: np.ndarray
    name: list
    highway: list
    bridge: np.ndarray
    geometry: list  # per state, (k, 2) arrays of lat/lon from tail to head
    twin: np.ndarray
    first_out: list  # CSR of turns, as Python lists because the searches index them one element at a time
    arc_head: list
    arc_w: list
    first_in: list
    arc_tail: list
    arc_w_in: list
    orig: np.ndarray = None  # per state: the state it is a copy of (itself, unless split for a via-way ban)
    profile: str = "car"
    banned_sequences: int = 0
    vmax: float = 1.0  # fastest speed in m/s, for the A* heuristic
    restricted_turns: int = 0
    skipped_restrictions: int = 0

    @property
    def n(self):
        return len(self.tail)

    @property
    def m(self):
        return len(self.arc_head)

    def out_arcs(self, s):
        a, b = self.first_out[s], self.first_out[s + 1]
        return zip(self.arc_head[a:b], self.arc_w[a:b])

    def in_arcs(self, s):
        a, b = self.first_in[s], self.first_in[s + 1]
        return zip(self.arc_tail[a:b], self.arc_w_in[a:b])

    def sources(self, node):
        """States a trip from intersection `node` can start on, with the cost of driving them."""
        return [(int(s), float(self.time[s])) for s in self._leaving[node]]

    def targets(self, node):
        """States that arrive at intersection `node`."""
        return [int(s) for s in self._arriving[node]]

    def index(self):
        self._leaving = [[] for _ in range(len(self.lat))]
        self._arriving = [[] for _ in range(len(self.lat))]
        if self.orig is None:
            self.orig = np.arange(self.n)
        for s in range(self.n):
            if self.orig[s] == s:  # a split copy can only be entered by the turn it remembers
                self._leaving[int(self.tail[s])].append(s)
            self._arriving[int(self.head[s])].append(s)
        usable = np.array([bool(a) and bool(b) for a, b in zip(self._leaving, self._arriving)])
        self._usable = np.flatnonzero(usable)
        return self

    def snap(self, lat, lon):
        """The nearest intersection that a trip can both start and end at."""
        cand = self._usable
        d = haversine(np.full(len(cand), lat), np.full(len(cand), lon), self.lat[cand], self.lon[cand])
        return int(cand[int(np.argmin(d))])

    def path_nodes(self, states):
        if not states:
            return []
        return [int(self.tail[states[0]])] + [int(self.head[s]) for s in states]

    def path_cost(self, states):
        """Recompute a path's cost from the arcs, to check what a search reported."""
        if not states:
            return 0.0
        total = float(self.time[states[0]])
        for e, f in zip(states, states[1:]):
            w = dict(self.out_arcs(e)).get(f)
            if w is None:
                raise ValueError(f"no turn from {e} to {f}")
            total += w
        return total

    def restrict(self, keep):
        """The same graph with every state where keep is False cut off (no arcs in or out). Indices are kept."""
        keep = np.asarray(keep, bool)
        arcs = [(e, f, w) for e in range(self.n) if keep[e] for f, w in self.out_arcs(e) if keep[f]]
        g = Graph(**{k: getattr(self, k) for k in self.__dataclass_fields__})
        _set_arcs(g, arcs)
        return g.index()


def _set_arcs(g, arcs):
    n = g.n
    arcs.sort(key=lambda a: (a[0], a[1]))
    g.first_out = [0] * (n + 1)
    for e, _, _ in arcs:
        g.first_out[e + 1] += 1
    for i in range(n):
        g.first_out[i + 1] += g.first_out[i]
    g.arc_head = [f for _, f, _ in arcs]
    g.arc_w = [w for _, _, w in arcs]
    rev = sorted(arcs, key=lambda a: (a[1], a[0]))
    g.first_in = [0] * (n + 1)
    for _, f, _ in rev:
        g.first_in[f + 1] += 1
    for i in range(n):
        g.first_in[i + 1] += g.first_in[i]
    g.arc_tail = [e for e, _, _ in rev]
    g.arc_w_in = [w for _, _, w in rev]


def turns(seg: Segments, uturn_penalty=UTURN_PENALTY):
    """Permitted turns (e, f, weight) between directed segments, the via-way bans as forbidden state
    sequences, and how many turns the via-node restrictions removed."""
    out, into, by_way = {}, {}, {}
    for f, t in enumerate(seg.tail):
        out.setdefault(t, []).append(f)
    for e, h in enumerate(seg.head):
        into.setdefault(h, []).append(e)
    for e, w in enumerate(seg.way):
        by_way.setdefault(w, []).append(e)

    # Restrictions name ways; find the segments of those ways that end (from) or start (to) at the via node.
    banned, only, sequences = set(), {}, []
    for kind, from_way, via_kind, via, to_way in seg.restrictions:
        if via_kind == "way":
            sequences += _via_way_sequences(seg, out, by_way, kind, from_way, set(via), to_way)
            continue
        froms = [e for e in into.get(via[0], []) if seg.way[e] == from_way]
        tos = [f for f in out.get(via[0], []) if seg.way[f] == to_way]
        for e in froms:
            if kind.startswith("no_"):
                banned.update((e, f) for f in tos)
            elif kind.startswith("only_"):
                only.setdefault(e, set()).update(tos)

    arcs, removed = [], 0
    for e, h in enumerate(seg.head):
        options = out.get(h, [])
        ahead = [f for f in options if f != seg.twin[e]]
        for f in options:
            w = seg.time[f]
            if f == seg.twin[e]:
                if seg.profile == "walk":
                    pass  # pedestrians may turn round anywhere, for free
                elif ahead:
                    continue
                else:
                    w += uturn_penalty
            if (e, f) in banned or (e in only and f not in only[e] and f != seg.twin[e]):
                removed += 1
                continue
            arcs.append((e, f, w))
    return arcs, removed, sequences


def _via_way_sequences(seg, out, by_way, kind, from_way, via, to_way, max_via=12):
    """Forbidden sequences of segments for a restriction whose via is one or more ways: from-segment, the
    via segments in order, then the to-segment (for no_*), or any other exit from the last via segment
    (for only_*)."""
    found = []
    for e in by_way.get(from_way, []):
        stack = [[f] for f in out.get(seg.head[e], []) if seg.way[f] in via]
        while stack:
            path = stack.pop()
            last = path[-1]
            for g in out.get(seg.head[last], []):
                if g == seg.twin[last]:
                    continue
                if seg.way[g] == to_way:
                    if kind.startswith("no_"):
                        found.append((e, *path, g))
                    else:
                        found += [(e, *path, h) for h in out.get(seg.head[last], []) if h != g and h != seg.twin[last]]
                elif seg.way[g] in via and g not in path and len(path) < max_via:
                    stack.append(path + [g])
    return found


def split_states(n, arcs, sequences):
    """Make forbidden state sequences impossible by copying states (node splitting).

    For a banned sequence s0, s1, ..., sk, the turn s0 -> s1 is redirected to a copy of s1 that remembers it
    came from s0; that copy turns everywhere s1 does, except that the step towards s2 goes to a copy that
    remembers s0, s1, and so on, and the last copy has no turn onto sk. Shared prefixes share copies (a
    trie), so overlapping restrictions compose. Returns the new arcs and, per copy, its original state.
    """
    terminal = {tuple(q) for q in sequences}
    copy_of, orig = {}, []
    for q in terminal:
        for i in range(2, len(q)):
            p = q[:i]
            if p not in copy_of and p not in terminal:
                copy_of[p] = n + len(orig)
                orig.append(q[i - 1])
    if not copy_of:
        return arcs, []
    out = {}
    for e, f, w in arcs:
        out.setdefault(e, []).append((f, w))
    new = []
    for e, f, w in arcs:
        new.append((e, copy_of.get((e, f), f), w))
    for p, c in copy_of.items():
        for x, w in out.get(p[-1], []):
            q = p + (x,)
            if q in terminal:
                continue
            new.append((c, copy_of.get(q, x), w))
    return new, orig


def strongly_connected(n, arcs):
    """Component label per vertex (iterative Tarjan); label 0 is the largest component."""
    adj = [[] for _ in range(n)]
    for e, f, _ in arcs:
        adj[e].append(f)
    index = [-1] * n
    low = [0] * n
    on = [False] * n
    comp = [-1] * n
    stack, counter, ncomp = [], 0, 0
    for root in range(n):
        if index[root] != -1:
            continue
        work = [(root, 0)]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on[root] = True
        while work:
            v, i = work[-1]
            if i < len(adj[v]):
                work[-1] = (v, i + 1)
                w = adj[v][i]
                if index[w] == -1:
                    index[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on[w] = True
                    work.append((w, 0))
                elif on[w]:
                    low[v] = min(low[v], index[w])
            else:
                work.pop()
                if work:
                    u = work[-1][0]
                    low[u] = min(low[u], low[v])
                if low[v] == index[v]:
                    while True:
                        w = stack.pop()
                        on[w] = False
                        comp[w] = ncomp
                        if w == v:
                            break
                    ncomp += 1
    comp = np.array(comp)
    sizes = np.bincount(comp)
    order = np.argsort(-sizes)
    relabel = np.empty_like(order)
    relabel[order] = np.arange(len(order))
    return relabel[comp]


def build(seg: Segments, largest_component=True):
    """Turn a profile's segments into the routing graph, keeping only its largest strongly connected part
    so that every snapped start can reach every snapped end."""
    arcs, removed, sequences = turns(seg)
    base = len(seg.tail)
    arcs, copies = split_states(base, arcs, sequences)
    origin = list(range(base)) + copies  # state -> the segment it drives
    n = len(origin)
    keep = np.ones(n, bool)
    if largest_component and n:
        keep = strongly_connected(n, arcs) == 0
    old = np.flatnonzero(keep)
    new_of = -np.ones(n, int)
    new_of[old] = np.arange(len(old))
    arcs = [(int(new_of[e]), int(new_of[f]), w) for e, f, w in arcs if keep[e] and keep[f]]

    src = [origin[i] for i in old]
    node_ids = sorted({seg.tail[i] for i in src} | {seg.head[i] for i in src})
    node_of = {nid: k for k, nid in enumerate(node_ids)}
    g = Graph(
        lat=np.array([seg.coords[i][0] for i in node_ids]),
        lon=np.array([seg.coords[i][1] for i in node_ids]),
        osm_id=np.array(node_ids, dtype=np.int64),
        tail=np.array([node_of[seg.tail[i]] for i in src], dtype=np.int64),
        head=np.array([node_of[seg.head[i]] for i in src], dtype=np.int64),
        time=np.array([seg.time[i] for i in src]),
        length=np.array([seg.length[i] for i in src]),
        name=[seg.name[i] for i in src],
        highway=[seg.highway[i] for i in src],
        bridge=np.array([seg.bridge[i] for i in src], bool),
        geometry=[np.array(seg.geometry[i]) for i in src],
        twin=np.array([new_of[seg.twin[i]] if seg.twin[i] >= 0 and i == o else -1 for i, o in zip(src, old)], dtype=np.int64),
        # If a split cut the original off from the rest, its copy stands in for it.
        orig=np.array([new_of[i] if new_of[i] >= 0 else k for k, i in enumerate(src)], dtype=np.int64),
        first_out=[], arc_head=[], arc_w=[], first_in=[], arc_tail=[], arc_w_in=[],
        profile=seg.profile,
        restricted_turns=removed,
        banned_sequences=len(sequences),
        skipped_restrictions=seg.skipped_restrictions,
    )
    _set_arcs(g, arcs)
    g.vmax = float(np.max(g.length / g.time)) if g.n else 1.0
    return g.index()


def from_osm(path_or_elements, profile="car"):
    from .osm import load, segments

    elements = load(path_or_elements) if isinstance(path_or_elements, str) else path_or_elements
    return build(segments(elements, profile))


# --------------------------------------------------------------------------- compact form for the web page


def to_dict(g: Graph):
    """A JSON-friendly copy. Geometry is stored once per undirected segment, as 1e-6-degree integers."""
    seg_of, geoms, flip = [], [], []
    seen = {}
    for s in range(g.n):
        t = int(g.twin[s])
        if g.orig[s] != s:
            seg_of.append(seg_of[g.orig[s]])
            flip.append(flip[g.orig[s]])
        elif t >= 0 and t in seen:
            seg_of.append(seen[t])
            flip.append(1)
        else:
            seen[s] = len(geoms)
            seg_of.append(len(geoms))
            geoms.append(np.round(g.geometry[s] * 1e6).astype(np.int64).ravel().tolist())
            flip.append(0)
    names = sorted(set(g.name))
    name_of = {x: i for i, x in enumerate(names)}
    hws = sorted({h or "" for h in g.highway})
    hw_of = {x: i for i, x in enumerate(hws)}
    return {
        "profile": g.profile,
        "lat": np.round(g.lat * 1e6).astype(np.int64).tolist(),
        "lon": np.round(g.lon * 1e6).astype(np.int64).tolist(),
        "tail": g.tail.tolist(),
        "head": g.head.tolist(),
        "time": np.round(g.time, 3).tolist(),
        "length": np.round(g.length, 2).tolist(),
        "names": names,
        "name": [name_of[x] for x in g.name],
        "highways": hws,
        "highway": [hw_of[h or ""] for h in g.highway],
        "bridge": g.bridge.astype(int).tolist(),
        "segment": seg_of,
        "flip": flip,
        "geometry": geoms,
        "twin": g.twin.tolist(),
        "orig": g.orig.tolist(),
        "banned_sequences": g.banned_sequences,
        "first_out": g.first_out,
        "arc_head": g.arc_head,
        "arc_w": [round(w, 3) for w in g.arc_w],
        "vmax": g.vmax,
        "restricted_turns": g.restricted_turns,
        "skipped_restrictions": g.skipped_restrictions,
    }


def from_dict(d):
    n = len(d["tail"])
    geoms = [np.array(x, dtype=float).reshape(-1, 2) / 1e6 for x in d["geometry"]]
    geometry = [geoms[d["segment"][s]][::-1] if d["flip"][s] else geoms[d["segment"][s]] for s in range(n)]
    g = Graph(
        lat=np.array(d["lat"], float) / 1e6,
        lon=np.array(d["lon"], float) / 1e6,
        osm_id=np.zeros(len(d["lat"]), dtype=np.int64),
        tail=np.array(d["tail"], dtype=np.int64),
        head=np.array(d["head"], dtype=np.int64),
        time=np.array(d["time"], float),
        length=np.array(d["length"], float),
        name=[d["names"][i] for i in d["name"]],
        highway=[d["highways"][i] for i in d["highway"]],
        bridge=np.array(d["bridge"], bool),
        geometry=geometry,
        twin=np.array(d["twin"], dtype=np.int64),
        orig=np.array(d["orig"], dtype=np.int64),
        banned_sequences=d["banned_sequences"],
        first_out=[], arc_head=[], arc_w=[], first_in=[], arc_tail=[], arc_w_in=[],
        profile=d["profile"],
        vmax=d["vmax"],
        restricted_turns=d["restricted_turns"],
        skipped_restrictions=d["skipped_restrictions"],
    )
    arcs = [(e, d["arc_head"][k], d["arc_w"][k]) for e in range(n) for k in range(d["first_out"][e], d["first_out"][e + 1])]
    _set_arcs(g, arcs)
    return g.index()

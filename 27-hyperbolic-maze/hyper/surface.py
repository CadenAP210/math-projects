"""Closed hyperbolic surfaces tiled by heptagons, from the groups PSL(2, p).

The symmetries of the {7,3} tiling that keep orientation form the triangle group
    Delta = < A, B | A^7 = B^2 = (AB)^3 = 1 >.
Pick a in PSL(2, p) of order 7 and b of order 2 with (ab)^3 = 1 that together generate the whole group G.
Then A -> a, B -> b is a homomorphism of Delta onto G. Its kernel K contains no rotations (a, b and ab keep
their full orders), so the plane modulo K is a closed surface, still tiled by heptagons, with G acting as its
symmetries. A tile of the plane with frame M = word(A, B) lands on the room word(a, b) <a> of the surface:
one room per coset of <a>, |G| / 7 rooms in all. The surface has |G| / 2 edges and |G| / 3 corners, so its
Euler characteristic is |G| (1/7 - 1/2 + 1/3) = -|G| / 42 and its genus is 1 + |G| / 84, which meets
Hurwitz's bound of 84 (g - 1) symmetries for a surface of genus g exactly.

p = 7 gives the Klein quartic: 24 rooms, genus 3, 168 symmetries.
"""

from __future__ import annotations

from collections import deque

import numpy as np


def _mul(x, y, p):
    a, b, c, d = x
    e, f, g, h = y
    return ((a * e + b * g) % p, (a * f + b * h) % p, (c * e + d * g) % p, (c * f + d * h) % p)


def _canon(x, p):
    """Pick one of +-x so that PSL elements have a single name."""
    neg = tuple((-v) % p for v in x)
    return min(x, neg)


def _power(x, n, p):
    r = (1, 0, 0, 1)
    for _ in range(n):
        r = _mul(r, x, p)
    return r


def _is_identity(x, p):
    return _canon(x, p) == _canon((1, 0, 0, 1), p)


def _order(x, p, limit=20):
    r = x
    for n in range(1, limit + 1):
        if _is_identity(r, p):
            return n
        r = _mul(r, x, p)
    return None


def _generate(gens, p, cap):
    start = _canon((1, 0, 0, 1), p)
    seen = {start}
    dq = deque([start])
    while dq:
        x = dq.popleft()
        for g in gens:
            y = _canon(_mul(x, g, p), p)
            if y not in seen:
                seen.add(y)
                if len(seen) > cap:
                    return len(seen)
                dq.append(y)
    return len(seen)


def find_generators(p):
    """Search SL(2, p) for a (order 7), b (order 2) with (ab)^3 = 1 in PSL that generate all of PSL(2, p)."""
    size = p * (p * p - 1) // 2
    sl = [(a, b, c, d) for a in range(p) for b in range(p) for c in range(p) for d in range(p)
          if (a * d - b * c) % p == 1]
    sevens = [x for x in sl if _order(x, p) == 7]
    twos = [x for x in sl if _order(x, p) == 2]
    a = sevens[0]
    for b in twos:
        ab = _mul(a, b, p)
        if _order(ab, p) == 3 and _generate([a, b], p, size) == size:
            return a, b
    raise ValueError(f"no (2,3,7) generators in PSL(2,{p})")


# Found once with find_generators and fixed, so pages don't repeat the search.
KNOWN = {
    7: ((0, 1, 6, 2), (0, 2, 3, 0)),
    13: ((0, 1, 12, 3), (0, 3, 4, 0)),
    29: ((0, 1, 28, 3), (1, 11, 13, 28)),
}


class Surface:
    """The group G = PSL(2, p) with its right multiplications by a and b, and the rooms (cosets of <a>)."""

    def __init__(self, p, gens=None):
        self.p = p
        a, b = gens or KNOWN.get(p) or find_generators(p)
        self.gen_a, self.gen_b = a, b
        start = _canon((1, 0, 0, 1), p)
        index = {start: 0}
        elems = [start]
        Ra, Rb = [], []
        i = 0
        while i < len(elems):
            x = elems[i]
            row = []
            for g in (a, b):
                y = _canon(_mul(x, g, p), p)
                if y not in index:
                    index[y] = len(elems)
                    elems.append(y)
                row.append(index[y])
            Ra.append(row[0])
            Rb.append(row[1])
            i += 1
        self.order = len(elems)
        self.elems = elems
        self.Ra = np.array(Ra)
        self.Rb = np.array(Rb)
        # right multiplication by a^k, k = 0..6
        Rak = [np.arange(self.order)]
        for _ in range(6):
            Rak.append(self.Ra[Rak[-1]])
        self.Rak = np.array(Rak)
        # rooms: cosets g <a>; each element is rep a^shift
        room = np.full(self.order, -1)
        shift = np.full(self.order, -1)
        reps = []
        for g in range(self.order):
            if room[g] >= 0:
                continue
            r = len(reps)
            reps.append(g)
            for s in range(7):
                h = self.Rak[s, g]
                room[h] = r
                shift[h] = s
        self.room = room
        self.shift = shift
        self.reps = np.array(reps)
        self.rooms = len(reps)
        # room graph: room r, edge k -> element rep a^k b, which is (rep' a^s): neighbour rep', shared edge s
        nb = self.Rb[self.Rak[:, self.reps]].T  # (rooms, 7)
        self.nbr = room[nb]
        self.nbr_edge = shift[nb]

    def euler(self):
        """Count the surface's corners, edges and rooms from the room graph alone, and its Euler characteristic.

        Corner k of a room sits between its edges k and k+1, at the start of edge k+1 going anticlockwise.
        Crossing that edge is a half-turn, which reverses it, so in the neighbour (shared edge j) the corner is
        at the end of edge j: its corner j. Following that map around each corner and counting the orbits
        counts the corners."""
        F = self.rooms
        edges = {(min((r, k), (int(self.nbr[r, k]), int(self.nbr_edge[r, k]))))
                 for r in range(F) for k in range(7)}
        E = len(edges)
        seen = np.zeros((F, 7), dtype=bool)
        V = 0
        sizes = set()
        for r in range(F):
            for k in range(7):
                if seen[r, k]:
                    continue
                V += 1
                n = 0
                cr, ck = r, k
                while not seen[cr, ck]:
                    seen[cr, ck] = True
                    n += 1
                    e = (ck + 1) % 7
                    cr, ck = int(self.nbr[cr, e]), int(self.nbr_edge[cr, e])
                sizes.add(n)
        return {"V": V, "E": E, "F": F, "chi": V - E + F, "genus": (2 - (V - E + F)) // 2,
                "corner_degrees": sorted(sizes)}

    def step(self, g, k):
        """Group element after stepping from frame g through its edge k: g a^k b."""
        return int(self.Rb[self.Rak[k, g]])

    def lift(self, tiling, g0=0):
        """Group element of every tile of a generated tiling, with tile 0 at g0.

        New tiles were made as M[parent] A^k B, so their element is parent's element times a^k b."""
        el = np.full(tiling.n, -1)
        el[0] = g0
        for L in range(1, tiling.layers + 1):
            ts = np.where(tiling.layer == L)[0]
            el[ts] = self.Rb[self.Rak[tiling.parent_edge[ts], el[tiling.parent[ts]]]]
        return el

    def view(self, tiling, g0, doors):
        """What a walker at frame g0 sees: room of each tile and which of its doors are open."""
        el = self.lift(tiling, g0)
        room = self.room[el]
        s = self.shift[el]
        k = np.arange(7)
        open_ = doors[room[:, None], (s[:, None] + k[None, :]) % 7]
        return room, open_

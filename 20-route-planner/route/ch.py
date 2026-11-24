"""Contraction hierarchies (Geisberger, Sanders, Schultes and Delling, 2008).

Preprocessing removes states one at a time, least important first. Removing v would break every shortest
path u -> v -> w through it, so for each such pair a shortcut u -> w of weight w(u,v) + w(v,w) is added,
unless a local "witness" search finds a path from u to w that avoids v and is no longer. A limited witness
search may miss a witness and add a shortcut that wasn't needed; that costs space, never correctness.

The order makes the result a hierarchy: every shortest path in the original graph has an equally short
path in the overlay that climbs in rank and then descends (an "up-down" path), because each state on the
path that is lower than both its neighbours was bypassed by a shortcut, or by a witness of equal length,
when it was contracted. So a query only needs two searches that go upward only: forward from the sources
and backward from the targets. Both stay tiny.
"""

from __future__ import annotations

import heapq
import math
import time as clock

from .search import INF, Result


class ContractionHierarchy:
    def __init__(self, g, witness_settled=60, hop_limit=8, record_order=False, weights=(2, 1, 1)):
        t0 = clock.perf_counter()
        self.g = g
        n = g.n
        out = [dict() for _ in range(n)]
        inn = [dict() for _ in range(n)]
        for v in range(n):
            for w, c in g.out_arcs(v):
                if v != w and c < out[v].get(w, INF):
                    out[v][w] = c
                    inn[w][v] = c
        self.middle = {}
        level = [0] * n
        deleted_nbrs = [0] * n
        contracted = bytearray(n)
        self.witness_settled = witness_settled
        self.hop_limit = hop_limit

        def witness(u, targets, skip, limit):
            """Bounded Dijkstra from u, ignoring `skip` and contracted states. Returns distances found."""
            dist = {u: 0.0}
            heap = [(0.0, 0, u)]
            remaining = set(targets)
            settled = 0
            while heap and remaining and settled < witness_settled:
                d, hops, x = heapq.heappop(heap)
                if d > dist.get(x, INF):
                    continue
                if d > limit:
                    break
                settled += 1
                remaining.discard(x)
                if hops >= hop_limit:
                    continue
                for y, c in out[x].items():
                    if y == skip or contracted[y]:
                        continue
                    nd = d + c
                    if nd < dist.get(y, INF):
                        dist[y] = nd
                        heapq.heappush(heap, (nd, hops + 1, y))
            return dist

        def shortcuts(v):
            """The shortcuts contracting v would need right now."""
            need = []
            ins = [(u, c) for u, c in inn[v].items() if not contracted[u]]
            outs = [(w, c) for w, c in out[v].items() if not contracted[w]]
            if not ins or not outs:
                return need
            max_out = max(c for _, c in outs)
            for u, cu in ins:
                dist = witness(u, [w for w, _ in outs if w != u], v, cu + max_out)
                for w, cw in outs:
                    if w == u:
                        continue
                    via = cu + cw
                    if dist.get(w, INF) > via:
                        need.append((u, w, via))
            return need

        def priority(v):
            need = shortcuts(v)
            degree = sum(1 for u in inn[v] if not contracted[u]) + sum(1 for w in out[v] if not contracted[w])
            a, b, c = weights
            return a * (len(need) - degree) + b * deleted_nbrs[v] + c * level[v], need

        heap = [(priority(v)[0], v) for v in range(n)]
        heapq.heapify(heap)
        rank = [0] * n
        r = 0
        self.order = [] if record_order else None
        added = 0
        while heap:
            p, v = heapq.heappop(heap)
            if contracted[v]:
                continue
            p_now, need = priority(v)
            if heap and p_now > heap[0][0]:
                heapq.heappush(heap, (p_now, v))  # lazy update: importance grew, try again later
                continue
            for u, w, c in need:
                if c < out[u].get(w, INF):
                    out[u][w] = c
                    inn[w][u] = c
                    self.middle[(u, w)] = v
                    added += 1
            contracted[v] = 1
            rank[v] = r
            r += 1
            if self.order is not None:
                self.order.append(v)
            for x in list(inn[v]) + list(out[v]):
                if not contracted[x]:
                    deleted_nbrs[x] += 1
                    level[x] = max(level[x], level[v] + 1)

        # Upward graph for forward searches, and the reversed downward graph for backward searches.
        self.rank = rank
        self.up = [[(w, c) for w, c in out[v].items() if rank[w] > rank[v]] for v in range(n)]
        self.down_in = [[(u, c) for u, c in inn[v].items() if rank[u] > rank[v]] for v in range(n)]
        self.shortcuts = added
        self.arcs = sum(map(len, self.up)) + sum(map(len, self.down_in))
        self.seconds = clock.perf_counter() - t0

    def query(self, sources, targets, record=False, stall=True):
        """Bidirectional upward Dijkstra. Each side stops once its queue head reaches the best path found,
        since every later label in that direction is at least as large. With stall-on-demand, a state is not
        expanded when a higher state already reaches it more cheaply: its label can't be on a shortest path."""
        t0 = clock.perf_counter()
        up, down_in, rank = self.up, self.down_in, self.rank
        df, db, pf, pb = {}, {}, {}, {}
        hf, hb = [], []
        for s, c in sources:
            if c < df.get(s, INF):
                df[s], pf[s] = c, -1
                heapq.heappush(hf, (c, s))
        for t in targets:
            db[t], pb[t] = 0.0, -1
            heapq.heappush(hb, (0.0, t))
        mu, meet = INF, -1
        settled, order = 0, []
        done_f, done_b = set(), set()
        while (hf and hf[0][0] < mu) or (hb and hb[0][0] < mu):
            forward = bool(hf) and hf[0][0] < mu and (not hb or hb[0][0] >= mu or hf[0][0] <= hb[0][0])
            heap, dist, other, pred, done, adj, back = (
                (hf, df, db, pf, done_f, up, down_in) if forward else (hb, db, df, pb, done_b, down_in, up)
            )
            d, v = heapq.heappop(heap)
            if v in done or d > dist.get(v, INF):
                continue
            done.add(v)
            if v in other and d + other[v] < mu:
                mu, meet = d + other[v], v
            if stall and any(dist.get(u, INF) + c < d for u, c in self._stall_arcs(v, forward)):
                continue
            settled += 1
            if record:
                order.append(v if forward else -v - 1)
            for w, c in adj[v]:
                nd = d + c
                if nd < dist.get(w, INF):
                    dist[w] = nd
                    pred[w] = v
                    heapq.heappush(heap, (nd, w))
        if meet < 0:
            return Result(INF, [], settled, clock.perf_counter() - t0, order)
        up_path = []
        v = meet
        while v != -1:
            up_path.append(v)
            v = pf[v]
        up_path.reverse()
        v = pb[meet]
        while v != -1:
            up_path.append(v)
            v = pb[v]
        path = self.unpack(up_path)
        return Result(mu, path, settled, clock.perf_counter() - t0, order, {"overlay": up_path})

    def _stall_arcs(self, v, forward):
        # A forward label at v can be beaten by an arc u -> v from a higher u, which lives in down_in[v];
        # a backward label by an arc v -> w to a higher w, which lives in up[v].
        return self.down_in[v] if forward else self.up[v]

    def unpack(self, overlay_path):
        """Replace shortcuts by the two arcs they stand for, recursively, to get the real path."""
        path = [overlay_path[0]] if overlay_path else []
        stack = []
        for a, b in zip(overlay_path, overlay_path[1:]):
            stack.append((a, b))
            while stack:
                u, w = stack.pop()
                m = self.middle.get((u, w))
                if m is None:
                    path.append(w)
                else:
                    stack.append((m, w))
                    stack.append((u, m))
        return path

    def table(self, source_sets, target_sets):
        """Many-to-many distances with buckets (Knopp et al. 2007): one backward upward search per target
        leaves (target, distance) in a bucket at each state it reaches; one forward upward search per source
        then reads the buckets of the states it reaches. D[i][j] = min over meeting states."""
        buckets = {}
        for j, targets in enumerate(target_sets):
            dist = self._upward(((t, 0.0) for t in targets), self.down_in)
            for v, d in dist.items():
                buckets.setdefault(v, []).append((j, d))
        D = [[INF] * len(target_sets) for _ in source_sets]
        for i, sources in enumerate(source_sets):
            row = D[i]
            for v, d in self._upward(sources, self.up).items():
                for j, e in buckets.get(v, ()):
                    if d + e < row[j]:
                        row[j] = d + e
        return D

    @staticmethod
    def _upward(starts, adj):
        dist = {}
        heap = []
        for s, c in starts:
            if c < dist.get(s, INF):
                dist[s] = c
                heapq.heappush(heap, (c, s))
        done = set()
        while heap:
            d, v = heapq.heappop(heap)
            if v in done:
                continue
            done.add(v)
            for w, c in adj[v]:
                nd = d + c
                if nd < dist.get(w, INF):
                    dist[w] = nd
                    heapq.heappush(heap, (nd, w))
        return dist

    def to_dict(self):
        return {
            "rank": self.rank,
            "up": [[w for w, _ in a] for a in self.up],
            "up_w": [[round(c, 3) for _, c in a] for a in self.up],
            "down": [[u for u, _ in a] for a in self.down_in],
            "down_w": [[round(c, 3) for _, c in a] for a in self.down_in],
            "middle": [[u, w, m] for (u, w), m in self.middle.items()],
            "seconds": self.seconds,
            "shortcuts": self.shortcuts,
        }

    @classmethod
    def from_dict(cls, g, d):
        ch = cls.__new__(cls)
        ch.g = g
        ch.rank = d["rank"]
        n = len(ch.rank)
        ch.up = [list(zip(ws, cs)) for ws, cs in zip(d["up"], d["up_w"])]
        ch.down_in = [list(zip(ws, cs)) for ws, cs in zip(d["down"], d["down_w"])]
        ch.middle = {(u, w): m for u, w, m in d["middle"]}
        ch.shortcuts = d["shortcuts"]
        ch.seconds = d["seconds"]
        ch.arcs = sum(map(len, ch.up)) + sum(map(len, ch.down_in))
        return ch

"""Which roads go under water at a given sea level.

Ground heights come from Mapzen/AWS Terrarium tiles (USGS 3DEP bare-earth lidar in Key West), in metres
above NAVD88. A cell floods when the sea can reach it: water fills from the open sea inward, and a low
spot behind a ridge stays dry until the water tops the ridge. The level at which each cell first gets wet
is its *spill level*,

    spill(c) = max(elevation(c), min over neighbours n of spill(n)),   spill = elevation on the open sea,

which is a shortest-path problem with max in place of + (a bottleneck path from the sea). Priority-flood
(Barnes, Lehman and Mulla, 2014) solves it exactly the way Dijkstra solves the ordinary one: pop the lowest
cell, and its spill level is final.

A road segment closes when water stands more than CLOSED_DEPTH on any point of it (six inches stalls most
cars, says the US National Weather Service). Bridge decks are above the ground model and never close.
"""

from __future__ import annotations

import heapq
import math
import os

import numpy as np

CLOSED_DEPTH = 0.15  # metres
TILE = 256
NAVD88_ABOVE_MLLW = 1.928 - 1.39  # Key West station datums (NOAA 8724580), metres


def tile_of(lat, lon, z):
    n = 2**z
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    x = (lon + 180) / 360 * n
    y = (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n
    return x, y


def lonlat_of(px, py, z):
    """Global pixel coordinates (any real number) to lon, lat in degrees."""
    n = TILE * 2**z
    lon = px / n * 360 - 180
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * py / n))))
    return lon, lat


class Grid:
    """A mosaic of Terrarium tiles: elev[r, c] in metres, with the global pixel offset of its corner."""

    def __init__(self, elev, z, px0, py0):
        self.elev = elev
        self.z = z
        self.px0 = px0
        self.py0 = py0
        self.spill = None

    @classmethod
    def from_tiles(cls, folder, z=15):
        from PIL import Image

        tiles = {}
        for name in os.listdir(folder):
            if name.endswith(".png") and name.startswith(f"{z}_"):
                _, x, y = name[:-4].split("_")
                tiles[int(x), int(y)] = os.path.join(folder, name)
        xs = sorted({x for x, _ in tiles})
        ys = sorted({y for _, y in tiles})
        elev = np.zeros((len(ys) * TILE, len(xs) * TILE), np.float32)
        for (x, y), path in tiles.items():
            rgb = np.asarray(Image.open(path).convert("RGB")).astype(np.float32)
            h = rgb[..., 0] * 256 + rgb[..., 1] + rgb[..., 2] / 256 - 32768
            r0, c0 = (y - ys[0]) * TILE, (x - xs[0]) * TILE
            elev[r0 : r0 + TILE, c0 : c0 + TILE] = h
        return cls(elev, z, xs[0] * TILE, ys[0] * TILE)

    def cell(self, lat, lon):
        x, y = tile_of(lat, lon, self.z)
        c = np.floor(np.asarray(x) * TILE - self.px0).astype(int)
        r = np.floor(np.asarray(y) * TILE - self.py0).astype(int)
        return np.clip(r, 0, self.elev.shape[0] - 1), np.clip(c, 0, self.elev.shape[1] - 1)

    def flood_fill(self):
        self.spill = priority_flood(self.elev)
        return self

    def cell_size(self):
        lat = lonlat_of(self.px0, self.py0 + self.elev.shape[0] / 2, self.z)[1]
        return 40_075_016.7 * math.cos(math.radians(float(lat))) / (TILE * 2**self.z)


def priority_flood(elev, seeds=None):
    """Spill level of every cell, flooding from the border (the open sea) with 4-neighbour moves.

    Correctness is Dijkstra's argument with max for +: the popped cell has the lowest tentative level in the
    queue, and any other route from the sea to it must leave the finished region through a queued cell
    whose level is already at least that, and levels never fall along a route.
    """
    rows, cols = elev.shape
    flat = elev.ravel().astype(float).tolist()
    spill = [math.inf] * (rows * cols)
    done = bytearray(rows * cols)
    heap = []
    if seeds is None:
        border = [r * cols for r in range(rows)] + [r * cols + cols - 1 for r in range(rows)]
        border += list(range(cols)) + [(rows - 1) * cols + c for c in range(cols)]
        seeds = border
    for i in seeds:
        if flat[i] < spill[i]:
            spill[i] = flat[i]
            heap.append((flat[i], i))
    heapq.heapify(heap)
    push, pop = heapq.heappush, heapq.heappop
    while heap:
        level, i = pop(heap)
        if done[i]:
            continue
        done[i] = 1
        r, c = divmod(i, cols)
        for j in (i - cols if r else -1, i + cols if r + 1 < rows else -1, i - 1 if c else -1, i + 1 if c + 1 < cols else -1):
            if j < 0 or done[j]:
                continue
            v = flat[j] if flat[j] > level else level
            if v < spill[j]:
                spill[j] = v
                push(heap, (v, j))
    return np.array(spill, np.float32).reshape(rows, cols)


def sample(points, step):
    """Points every `step` metres along a polyline of (lat, lon), ends included."""
    from .osm import haversine

    out = [points[0]]
    for a, b in zip(points, points[1:]):
        d = haversine(a[0], a[1], b[0], b[1])
        k = max(1, int(math.ceil(d / step)))
        for t in range(1, k + 1):
            out.append((a[0] + (b[0] - a[0]) * t / k, a[1] + (b[1] - a[1]) * t / k))
    return np.array(out)


def closure_levels(g, grid, depth=CLOSED_DEPTH):
    """Water level (m above NAVD88) at which each state's road first has `depth` of water on it."""
    step = grid.cell_size() / 2
    out = np.full(g.n, np.inf)
    for s in range(g.n):
        if g.orig[s] != s:
            continue
        if g.bridge[s]:
            continue
        pts = sample(g.geometry[s], step)
        r, c = grid.cell(pts[:, 0], pts[:, 1])
        out[s] = float(np.min(np.maximum(grid.spill[r, c], grid.elev[r, c] + depth)))
    out = out[g.orig]  # copies made for via-way bans flood with their original
    return out


def mllw_to_navd88(h):
    return h - NAVD88_ABOVE_MLLW


def navd88_to_mllw(h):
    return h + NAVD88_ABOVE_MLLW

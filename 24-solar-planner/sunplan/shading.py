"""Shade from neighbouring buildings and trees, by ray casting.

The scene is in metres: x east, y north, z up, with the origin at ground level under the middle of the array.
Obstacles are

    Box     a building: a rectangle on the ground (centre, width along its own x, depth, rotation) extruded to a
            height; opaque.
    Tree    a trunk (opaque vertical cylinder) and a crown (sphere). Leaves let some light through, so a ray
            through the crown keeps exp(−k·L) of its beam, where L is the chord length inside the sphere
            (Beer–Lambert; k = 0.5 m⁻¹ by default, so a 6 m chord passes 5%).

The array is a grid of sample points on the panel plane. For a sun direction ŝ, each sample casts the ray
p + t ŝ (t > 0), and its transmitted fraction is the product over everything the ray crosses. A module's
beam fraction is then either the mean over its samples (module-level power electronics: each module produces in
proportion to its own light) or, for a string inverter without optimizers, the whole string runs at the level
of its most shaded module, a pessimistic bound since bypass diodes recover part of it.

Shade changes slowly with sun position, so it is computed once on a grid of sun azimuth × elevation (2° × 2°)
and interpolated for each hour. The sky is handled the same way: the panel's view of the sky dome is sampled
with cosine-weighted directions, and the shaded share of that view scales the sky diffuse light.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

D2R = np.pi / 180.0


@dataclass
class Box:
    cx: float
    cy: float
    width: float
    depth: float
    height: float
    rotation: float = 0.0  # degrees, counter-clockwise from east


@dataclass
class Tree:
    x: float
    y: float
    crown_z: float      # height of the crown's centre
    crown_r: float
    trunk_r: float = 0.2
    k: float = 0.5      # leaf extinction per metre


@dataclass
class Array:
    """A rectangular array on a roof plane. The bottom edge's midpoint is at (0, 0, eave_z); the panel faces
    azimuth (° clockwise from north) and is tilted from horizontal; modules are laid in rows × cols."""
    tilt: float = 20.0
    azimuth: float = 180.0
    eave_z: float = 3.5
    rows: int = 2
    cols: int = 10
    module_w: float = 1.13
    module_h: float = 1.72
    samples: int = 3  # per module side


@dataclass
class Scene:
    array: Array = field(default_factory=Array)
    boxes: list = field(default_factory=list)
    trees: list = field(default_factory=list)


def panel_frame(a: Array):
    """Unit vectors: across the array (horizontal, along the eave), up the slope, and the panel normal."""
    az, tl = a.azimuth * D2R, a.tilt * D2R
    facing = np.array([np.sin(az), np.cos(az), 0.0])        # horizontal direction the panel faces
    across = np.array([np.cos(az), -np.sin(az), 0.0])       # 90° clockwise from facing... along the eave
    up = -facing * np.cos(tl) + np.array([0, 0, 1.0]) * np.sin(tl)
    normal = facing * np.sin(tl) + np.array([0, 0, 1.0]) * np.cos(tl)
    return across, up, normal


def sample_points(a: Array):
    """Sample points (N × 3) and the module index of each."""
    across, up, normal = panel_frame(a)
    W, H = a.cols * a.module_w, a.rows * a.module_h
    pts, mod = [], []
    s = a.samples
    for r in range(a.rows):
        for c in range(a.cols):
            for i in range(s):
                for j in range(s):
                    u = -W / 2 + (c + (i + 0.5) / s) * a.module_w
                    v = (r + (j + 0.5) / s) * a.module_h
                    pts.append(np.array([0, 0, a.eave_z]) + u * across + v * up + 0.05 * normal)
                    mod.append(r * a.cols + c)
    return np.array(pts), np.array(mod)


def direction(az_deg, el_deg):
    az, el = np.asarray(az_deg) * D2R, np.asarray(el_deg) * D2R
    return np.stack([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)], axis=-1)


def _box_hit(o, d, box: Box):
    """Slab test in the box's own frame. o: (N, 3) origins, d: (3,) direction. True where the ray hits."""
    rot = -box.rotation * D2R
    c, s = np.cos(rot), np.sin(rot)
    ox, oy = o[:, 0] - box.cx, o[:, 1] - box.cy
    lo = np.stack([c * ox - s * oy, s * ox + c * oy, o[:, 2]], axis=1)
    ld = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]])
    half = np.array([box.width / 2, box.depth / 2])
    tmin = np.zeros(len(o))
    tmax = np.full(len(o), np.inf)
    for k in range(3):
        lo_k = -half[k] if k < 2 else 0.0
        hi_k = half[k] if k < 2 else box.height
        if abs(ld[k]) < 1e-12:
            inside = (lo[:, k] >= lo_k) & (lo[:, k] <= hi_k)
            tmax = np.where(inside, tmax, -np.inf)
            continue
        t1 = (lo_k - lo[:, k]) / ld[k]
        t2 = (hi_k - lo[:, k]) / ld[k]
        tmin = np.maximum(tmin, np.minimum(t1, t2))
        tmax = np.minimum(tmax, np.maximum(t1, t2))
    return tmax > np.maximum(tmin, 1e-9)


def _tree_transmission(o, d, tree: Tree):
    """Fraction of a ray's light that passes the tree: Beer–Lambert through the crown, zero if the trunk is hit."""
    cen = np.array([tree.x, tree.y, tree.crown_z])
    oc = o - cen
    bq = oc @ d
    cq = (oc * oc).sum(1) - tree.crown_r**2
    disc = bq * bq - cq
    root = np.sqrt(np.maximum(disc, 0.0))
    t0, t1 = -bq - root, -bq + root
    chord = np.where(disc > 0, np.maximum(t1, 0.0) - np.maximum(t0, 0.0), 0.0)
    trans = np.exp(-tree.k * np.maximum(chord, 0.0))
    # Trunk: infinite vertical cylinder of radius trunk_r, cut at the crown's bottom.
    dx, dy = d[0], d[1]
    ox, oy = o[:, 0] - tree.x, o[:, 1] - tree.y
    a = dx * dx + dy * dy
    if a > 1e-12:
        b = ox * dx + oy * dy
        cc = ox * ox + oy * oy - tree.trunk_r**2
        dd = b * b - a * cc
        tt = (-b - np.sqrt(np.maximum(dd, 0))) / a
        z = o[:, 2] + tt * d[2]
        hit = (dd > 0) & (tt > 0) & (z >= 0) & (z <= tree.crown_z - 0.6 * tree.crown_r)
        trans = np.where(hit, 0.0, trans)
    return trans


def transmission(scene: Scene, pts, d):
    """Unshaded fraction of the beam at each sample point for one sun direction."""
    t = np.ones(len(pts))
    for b in scene.boxes:
        t = np.where(_box_hit(pts, d, b), 0.0, t)
    for tr in scene.trees:
        t = t * _tree_transmission(pts, d, tr)
    return t


def shade_table(scene: Scene, step: float = 2.0):
    """Beam fraction on a grid of sun positions, for both electrical assumptions. Rows are elevation
    (step/2 … 90), columns azimuth (0 … 360)."""
    pts, mod = sample_points(scene.array)
    _, _, normal = panel_frame(scene.array)
    az = np.arange(0.0, 360.0 + step / 2, step)
    el = np.arange(step / 2, 90.0, step)
    nm = mod.max() + 1
    mlpe = np.ones((len(el), len(az)))
    string = np.ones((len(el), len(az)))
    for i, e in enumerate(el):
        for j, a in enumerate(az):
            d = direction(a, e)
            if d @ normal <= 0:
                continue  # sun behind the panel: no beam anyway
            tr = transmission(scene, pts, d)
            per_mod = np.bincount(mod, tr, nm) / np.bincount(mod, None, nm)
            mlpe[i, j] = per_mod.mean()
            string[i, j] = per_mod.min()
    return {"az": az, "el": el, "mlpe": mlpe, "string": string}


def lookup(table: dict, key: str, sun_az, sun_el):
    """Bilinear interpolation of a shade table at the given sun positions (elevation ≤ 0 gives 1)."""
    az = np.mod(np.asarray(sun_az, dtype=float), 360.0)
    el = np.asarray(sun_el, dtype=float)
    A, E, V = table["az"], table["el"], table[key]
    step = A[1] - A[0]
    fj = np.clip(az / step, 0, len(A) - 1.000001)
    fi = np.clip((el - E[0]) / step, 0, len(E) - 1.000001)
    j0, i0 = fj.astype(int), fi.astype(int)
    wj, wi = fj - j0, fi - i0
    v = (V[i0, j0] * (1 - wi) * (1 - wj) + V[i0, j0 + 1] * (1 - wi) * wj
         + V[i0 + 1, j0] * wi * (1 - wj) + V[i0 + 1, j0 + 1] * wi * wj)
    return np.where(el > 0, v, 1.0)


def sky_view(scene: Scene, n: int = 600, seed: int = 0) -> float:
    """Share of the panel's cosine-weighted view of the sky that is not blocked: Monte Carlo over directions
    drawn with density ∝ cos θ about the panel normal (Malley's method), counting only those above the
    horizon, averaged over the sample points."""
    rng = np.random.default_rng(seed)
    pts, _ = sample_points(scene.array)
    across, up, normal = panel_frame(scene.array)
    r = np.sqrt(rng.random(n))
    phi = 2 * np.pi * rng.random(n)
    x, y = r * np.cos(phi), r * np.sin(phi)
    zz = np.sqrt(np.maximum(1 - r * r, 0))
    dirs = x[:, None] * across + y[:, None] * up + zz[:, None] * normal
    sky = dirs[:, 2] > 0
    if not scene.boxes and not scene.trees:
        return 1.0
    tot = 0.0
    for d in dirs[sky]:
        tot += transmission(scene, pts, d).mean()
    return float(tot / max(sky.sum(), 1))


def example_scene() -> Scene:
    """A Miami street: a two-storey neighbour to the south-east, a live oak to the south-west and a royal palm
    to the west of a 20-module array on a south-facing roof."""
    return Scene(
        array=Array(),
        boxes=[Box(cx=9.0, cy=-12.0, width=10.0, depth=8.0, height=7.0, rotation=0.0)],
        trees=[Tree(x=-8.0, y=-9.0, crown_z=8.0, crown_r=5.0, trunk_r=0.4),
               Tree(x=-11.0, y=1.0, crown_z=14.0, crown_r=2.5, trunk_r=0.25, k=0.8)],
    )

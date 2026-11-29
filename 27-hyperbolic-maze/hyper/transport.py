"""Walking through the tiling with a compass that is carried without ever being turned.

A walker sits at a tile centre facing some direction. A step through edge k slides them along the geodesic
from the centre through that edge's midpoint to the next centre. Sliding along a geodesic is how a tangent
vector is parallel transported, so a compass needle carried this way keeps its angle to the path.

Back at the starting room after a closed walk, the needle no longer points where it started. Gauss–Bonnet
says by how much: in a plane of curvature -1 the turn equals the area enclosed (clockwise for an
anticlockwise loop). The enclosed area can be counted independently. The loop through tile centres is made
of sides of the dual tiling {q, p}, whose faces surround the corners of {p, q}, so the area is the number of
corners inside (counted with winding number) times the area of one dual face, (q - 2) pi - q (2 pi / p).
"""

from __future__ import annotations

import numpy as np

from . import mobius as mb
from .tiling import Tiling, generators


def needle_rule(tiling: Tiling, needle, t, k):
    """Needle angle in the next tile's frame after stepping from tile t through edge k: the bookkeeping rule
    the game uses. Relative to the direction of travel the angle is unchanged; travel leaves along edge k
    and arrives pointing away from the shared edge j, which in the new frame is at 2 pi j / p + pi."""
    p = tiling.p
    j = tiling.nbr_edge[t, k]
    return np.mod(needle - 2 * np.pi * k / p + 2 * np.pi * j / p + np.pi, 2 * np.pi)


def carry(tiling: Tiling, start, exits, needle=0.0):
    """Walk from `start` taking the given edges, carrying the needle two ways.

    1. With the rule above, step by step.
    2. By composing the actual slides as Möbius maps. F is the walker's carried frame. Each slide is aimed
       at the next tile's centre as seen in that frame, d = arg F^-1(centre), and F <- F R(d) T(2 r) R(-d).
       Only at the end is F compared with the stored map of the final tile. That comparison is a pure turn
       about the tile's centre, and its angle is the holonomy. No edge numbering is used.
    Returns the final tile and both needle angles in that tile's frame."""
    r = tiling.r_in
    t = start
    nu = needle
    F = tiling.M(start)
    for k in exits:
        nu = needle_rule(tiling, nu, t, k)
        t = tiling.nbr[t, k]
        assert t >= 0, "walked off the tiling"
        d = np.angle(mb.apply(mb.inverse(F), mb.origin_image(tiling.M(t))))
        F = mb.compose(F, mb.compose(mb.rotation(d), mb.compose(mb.translation(2 * r), mb.rotation(-d))))
    rel = mb.compose(mb.inverse(tiling.M(t)), F)
    assert abs(rel[1]) < 1e-7 * abs(rel[0])
    composed = np.mod(needle + mb.rotation_angle(rel), 2 * np.pi)
    return t, nu, composed


def winding(points, polygon):
    """Winding number of each point about a closed polygon with straight sides."""
    pts = np.asarray(points)[:, None]
    v = np.asarray(polygon)[None, :] - pts
    w = np.roll(v, -1, axis=1)
    ang = np.angle(w / v)
    return np.rint(ang.sum(axis=1) / (2 * np.pi)).astype(int)


def dual_face_area(p, q):
    return (q - 2) * np.pi - q * 2 * np.pi / p


def enclosed_area(tiling: Tiling, tiles, corner_pos):
    """Signed area enclosed by the loop through the centres of `tiles` (closed, first = last).

    Works in the Klein model, where the loop's geodesic sides are straight, so a plain winding-number count
    is exact."""
    c = tiling.centres()[np.asarray(tiles[:-1])]
    wn = winding(mb.to_klein(corner_pos), mb.to_klein(c))
    return wn.sum() * dual_face_area(tiling.p, tiling.q), wn

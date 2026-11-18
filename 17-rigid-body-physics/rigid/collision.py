"""Step 3: collision detection for spheres and boxes, producing contact points and normals.

Every contact's normal points from body a toward body b, and depth > 0 means overlap.
The contact point sits halfway through the overlap. With margin > 0, points up to that far
apart are reported too, with negative depth: speculative contacts, which the solver uses to
keep a resting manifold from flickering and fast bodies from tunnelling.

Two convex shapes are apart if and only if some axis separates their projections
(the separating axis theorem). For two boxes it is enough to test 15 axes: the three
face normals of each box and the nine cross products of an edge from each. The axis with
the least overlap gives the contact normal; a face axis then gives a manifold of up to
four points by clipping one box's face against the other's, and an edge axis gives one
point where the two edges pass closest.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rigid.body import Body, Box, Sphere
from rigid.gjk import cross as gjk_cross

EDGE_PARALLEL = 1e-6  # cross products shorter than this are parallel edges: no new axis
# Prefer a face axis unless an edge axis is clearly shallower, and prefer the faces of the
# older body unless the other's are clearly shallower. Faces give stable multi-point
# manifolds, and a stable choice keeps contact features (and warm starting) from flickering:
# two stacked boxes tie exactly between the top face of one and the bottom face of the other.
REL_TOL = 0.95
ABS_TOL = 1e-3
MAX_POINTS = 4


@dataclass
class Contact:
    a: Body
    b: Body
    point: np.ndarray
    normal: np.ndarray
    depth: float
    feature: tuple = ()  # identifies the contact across frames, for warm starting


def collide(a: Body, b: Body, margin: float = 0.0, method: str = "auto") -> list[Contact]:
    """Contacts between a and b. Spheres and boxes have exact routines; anything involving a
    general convex polyhedron (or method="gjk") goes through GJK and EPA."""
    sa, sb = type(a.shape), type(b.shape)
    if method == "gjk" or sa not in (Sphere, Box) or sb not in (Sphere, Box):
        return convex_contacts(a, b, margin)
    if sa is Sphere and sb is Sphere:
        return sphere_sphere(a, b, margin)
    if sa is Box and sb is Sphere:
        return box_sphere(a, b, margin)
    if sa is Sphere and sb is Box:
        return [flip(c) for c in box_sphere(b, a, margin)]
    if sa is Box and sb is Box:
        return box_box(a, b, margin)
    raise TypeError(f"no collision routine for {sa.__name__} and {sb.__name__}")


def flip(c: Contact) -> Contact:
    return Contact(c.b, c.a, c.point, -c.normal, c.depth, c.feature)


def sphere_sphere(a: Body, b: Body, margin: float = 0.0) -> list[Contact]:
    d = b.position - a.position
    dist = float(np.linalg.norm(d))
    ra, rb = a.shape.radius, b.shape.radius
    if dist >= ra + rb + margin:
        return []
    n = d / dist if dist > 1e-12 else np.array([0.0, 1.0, 0.0])
    point = 0.5 * ((a.position + ra * n) + (b.position - rb * n))
    return [Contact(a, b, point, n, ra + rb - dist, ("ss",))]


def box_sphere(box: Body, ball: Body, margin: float = 0.0) -> list[Contact]:
    r = box.rotation()
    e = np.asarray(box.shape.half)
    radius = ball.shape.radius
    p = r.T @ (ball.position - box.position)  # sphere center in the box frame
    q = np.clip(p, -e, e)
    if np.any(p != q):
        d = p - q
        dist = float(np.linalg.norm(d))
        if dist >= radius + margin:
            return []
        n_local, depth, surface = d / dist, radius - dist, q
    else:
        # Center inside the box: leave through the nearest face.
        gaps = e - np.abs(p)
        k = int(np.argmin(gaps))
        n_local = np.zeros(3)
        n_local[k] = 1.0 if p[k] >= 0 else -1.0
        depth = radius + gaps[k]
        surface = p.copy()
        surface[k] = n_local[k] * e[k]
    n = r @ n_local
    surface_world = box.position + r @ surface
    point = 0.5 * (surface_world + ball.position - radius * n)
    return [Contact(box, ball, point, n, float(depth), ("bs",))]


def _frame(body: Body):
    return body.position, body.rotation(), np.asarray(body.shape.half, dtype=float)


def box_box_axes(a: Body, b: Body) -> list[tuple]:
    """All 15 candidate axes as (kind, overlap, axis, ids); overlap < 0 means that axis separates.

    Projected half-width of a box onto a unit axis L is sum_i e_i |R_i . L|, so the overlap is
    r_a + r_b - |d . L|. All 15 axes are evaluated at once as matrix products.
    """
    ca, ra, ea = _frame(a)
    cb, rb, eb = _frame(b)
    d = cb - ca
    fa, fb = ra.T, rb.T  # rows are each box's axes
    edges = np.cross(fa[:, None, :], fb[None, :, :]).reshape(9, 3)
    lengths = np.linalg.norm(edges, axis=1)
    keep = lengths >= EDGE_PARALLEL
    edges = edges[keep] / lengths[keep, None]
    axes = np.vstack([fa, fb, edges])
    overlap = np.abs(axes @ ra) @ ea + np.abs(axes @ rb) @ eb - np.abs(axes @ d)
    pairs = [(i, j) for i in range(3) for j in range(3)]
    ids = [("a", i) for i in range(3)] + [("b", j) for j in range(3)] + [p for p, k in zip(pairs, keep) if k]
    kinds = ["face"] * 6 + ["edge"] * int(keep.sum())
    return [(k, float(o), ax, i) for k, o, ax, i in zip(kinds, overlap, axes, ids)]


def box_box(a: Body, b: Body, margin: float = 0.0) -> list[Contact]:
    axes = box_box_axes(a, b)
    if any(overlap < -margin for _, overlap, _, _ in axes):
        return []
    first = "a" if a.serial <= b.serial else "b"
    face = min((t for t in axes if t[0] == "face" and t[3][0] == first), key=lambda t: t[1])
    other = min((t for t in axes if t[0] == "face" and t[3][0] != first), key=lambda t: t[1])
    if other[1] < REL_TOL * face[1] - ABS_TOL:
        face = other
    edges = [t for t in axes if t[0] == "edge"]
    edge = min(edges, key=lambda t: t[1]) if edges else None
    d = b.position - a.position
    if edge is not None and edge[1] < REL_TOL * face[1] - ABS_TOL:
        _, depth, axis, (i, j) = edge
        n = axis if axis @ d >= 0 else -axis
        return [_edge_contact(a, b, n, depth, i, j)]
    _, depth, axis, (owner, k) = face
    if owner == "a":
        n = axis if axis @ d >= 0 else -axis
        return _face_contacts(a, b, n, k, True, margin)
    n = axis if axis @ d >= 0 else -axis  # still from a toward b
    return _face_contacts(b, a, -n, k, False, margin)


def _edge_contact(a: Body, b: Body, n, depth: float, i: int, j: int) -> Contact:
    ca, ra, ea = _frame(a)
    cb, rb, eb = _frame(b)
    # The edge of a furthest along n, and the edge of b furthest along -n.
    pa = ca + sum(np.sign(ra[:, k] @ n) * ea[k] * ra[:, k] for k in range(3) if k != i)
    pb = cb - sum(np.sign(rb[:, k] @ n) * eb[k] * rb[:, k] for k in range(3) if k != j)
    ua, ub = ra[:, i], rb[:, j]
    # Closest points of the lines pa + s ua and pb + t ub, clamped to the edges.
    w = pa - pb
    b_ = ua @ ub
    denom = 1.0 - b_ * b_
    s = (b_ * (ub @ w) - (ua @ w)) / denom
    t = ((ub @ w) - b_ * (ua @ w)) / denom
    s = float(np.clip(s, -ea[i], ea[i]))
    t = float(np.clip(t, -eb[j], eb[j]))
    point = 0.5 * ((pa + s * ua) + (pb + t * ub))
    return Contact(a, b, point, n, float(depth), ("ee", i, j))


def _face_contacts(ref: Body, inc: Body, n, k: int, reference_is_a: bool, margin: float) -> list[Contact]:
    """Clip the incident box's face against the reference face whose outward normal is n."""
    cr, rr, er = _frame(ref)
    ci, ri, ei = _frame(inc)
    # Incident face: the one whose outward normal is most nearly -n.
    dots = ri.T @ n
    m = int(np.argmax(np.abs(dots)))
    sign = -np.sign(dots[m])
    u, v = [x for x in range(3) if x != m]
    center = ci + sign * ei[m] * ri[:, m]
    du, dv = ei[u] * ri[:, u], ei[v] * ri[:, v]
    polygon = [center + du + dv, center - du + dv, center - du - dv, center + du - dv]
    ids = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
    polygon = [(p, ("v", m, sign) + i) for p, i in zip(polygon, ids)]

    for x in range(3):
        if x == k:
            continue
        axis = rr[:, x]
        offset = axis @ cr
        polygon = _clip(polygon, axis, offset + er[x], ("c", x, 1))
        polygon = _clip(polygon, -axis, -offset + er[x], ("c", x, -1))
        if not polygon:
            return []

    face_offset = n @ cr + er[k]
    points = []
    for p, feature in polygon:
        separation = float(n @ p - face_offset)
        if separation <= margin:
            points.append((p - 0.5 * separation * n, -separation, feature))
    points = _reduce(points)
    a, b = (ref, inc) if reference_is_a else (inc, ref)
    normal = n if reference_is_a else -n
    tag = ("f", "a" if reference_is_a else "b", k)
    return [Contact(a, b, p, normal, depth, tag + feature) for p, depth, feature in points]


def _clip(polygon, normal, offset, feature):
    """Sutherland-Hodgman: keep the part of the polygon with normal . p <= offset."""
    out = []
    count = len(polygon)
    for idx in range(count):
        p, fp = polygon[idx]
        q, fq = polygon[(idx + 1) % count]
        dp = normal @ p - offset
        dq = normal @ q - offset
        if dp <= 0:
            out.append((p, fp))
        if (dp < 0 < dq) or (dq < 0 < dp):  # strictly crosses; touching vertices are kept as they are
            t = dp / (dp - dq)
            out.append((p + t * (q - p), feature + fp[-2:]))
    return out


def _reduce(points):
    """Keep at most four points: the deepest, then the ones spreading the manifold widest."""
    if len(points) <= MAX_POINTS:
        return points
    chosen = [max(range(len(points)), key=lambda i: points[i][1])]
    pos = [p for p, _, _ in points]
    chosen.append(max(range(len(points)), key=lambda i: np.sum((pos[i] - pos[chosen[0]]) ** 2)))
    a, b = pos[chosen[0]], pos[chosen[1]]
    areas = [np.cross(b - a, pos[i] - a) for i in range(len(points))]
    ref = max(range(len(points)), key=lambda i: np.linalg.norm(areas[i]))
    chosen.append(ref)
    side = areas[ref]
    chosen.append(min(range(len(points)), key=lambda i: areas[i] @ side))
    return [points[i] for i in dict.fromkeys(chosen)]


# Stretch goal: contacts for arbitrary convex shapes.

FACE_ALIGNED = 0.85  # a face within ~32 degrees of the contact normal can carry a manifold
FACE_TIE = 0.02


def convex_contacts(a: Body, b: Body, margin: float = 0.0) -> list[Contact]:
    """GJK for the gap (or EPA for the depth) and the normal, then a manifold by face clipping.

    EPA alone gives one deepest point, and a polyhedron resting on one point spins about it.
    So the normal picks a reference face (the face of either body most aligned with it) and
    an incident face (the other body's most opposed face), and the incident face is clipped
    to the reference face's side planes, exactly as for two boxes. Spheres, and edges
    meeting edges, keep the single point.
    """
    from rigid import gjk

    ra, rb = gjk.core_radius(a.shape), gjk.core_radius(b.shape)
    d, pa, pb, simplex = gjk.gjk(a, b)
    if d > 0:
        gap = d - ra - rb
        if gap >= margin:
            return []
        n = (pb - pa) / d
        depth = -gap
    else:
        depth, n, pa, pb = gjk.epa(a, b, simplex)
        if n is None:
            return []
        depth += ra + rb
    pa_s, pb_s = pa + ra * n, pb - rb * n
    single = [Contact(a, b, 0.5 * (pa_s + pb_s), n, float(depth), ("gjk",))]
    poly_a, poly_b = gjk.polytope(a.shape), gjk.polytope(b.shape)
    if poly_a is None or poly_b is None:
        return single
    manifold = _polytope_contacts(a, poly_a, b, poly_b, n, margin)
    return manifold or single


def _world_faces(body: Body, poly):
    r = body.rotation()
    return r, poly.normals @ r.T


def _polytope_contacts(a, poly_a, b, poly_b, n, margin):
    ra_m, na = _world_faces(a, poly_a)
    rb_m, nb = _world_faces(b, poly_b)
    fa = int(np.argmax(na @ n))
    fb = int(np.argmax(nb @ -n))
    da, db = float(na[fa] @ n), float(nb[fb] @ -n)
    if max(da, db) < FACE_ALIGNED:
        return []
    use_a = da > db + FACE_TIE or (abs(da - db) <= FACE_TIE and a.serial <= b.serial)
    if use_a:
        ref, ref_poly, ref_r, ref_face, ref_n = a, poly_a, ra_m, fa, na[fa]
        inc, inc_poly, inc_r, inc_normals = b, poly_b, rb_m, nb
    else:
        ref, ref_poly, ref_r, ref_face, ref_n = b, poly_b, rb_m, fb, nb[fb]
        inc, inc_poly, inc_r, inc_normals = a, poly_a, ra_m, na
    inc_face = int(np.argmin(inc_normals @ ref_n))
    polygon = [inc.position + inc_r @ inc_poly.vertices[i] for i in inc_poly.faces[inc_face]]
    ref_pts = [ref.position + ref_r @ ref_poly.vertices[i] for i in ref_poly.faces[ref_face]]
    for k in range(len(ref_pts)):
        p0, p1 = ref_pts[k], ref_pts[(k + 1) % len(ref_pts)]
        side = gjk_cross(p1 - p0, ref_n)
        side /= np.linalg.norm(side)
        polygon = _clip_plain(polygon, side, float(side @ p0))
        if not polygon:
            return []
    plane = float(ref_n @ ref_pts[0])
    points = []
    for p in polygon:
        s = float(ref_n @ p - plane)
        if s <= margin:
            points.append((p - 0.5 * s * ref_n, -s, ()))
    normal = ref_n if use_a else -ref_n
    tag = ("cf", "a" if use_a else "b", ref_face)
    return [Contact(a, b, p, normal, depth, tag) for p, depth, _ in _reduce(points)]


def _clip_plain(polygon, normal, offset):
    """Sutherland-Hodgman on bare points: keep normal . p <= offset."""
    out = []
    count = len(polygon)
    for i in range(count):
        p, q = polygon[i], polygon[(i + 1) % count]
        dp, dq = normal @ p - offset, normal @ q - offset
        if dp <= 0:
            out.append(p)
        if (dp < 0 < dq) or (dq < 0 < dp):
            out.append(p + dp / (dp - dq) * (q - p))
    return out

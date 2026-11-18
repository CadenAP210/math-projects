import numpy as np
import pytest

from rigid import quat
from rigid.body import Body, Box, Sphere
from rigid.collision import box_box_axes, box_sphere, collide
from rigid.convex import Convex, icosahedron, octahedron, prism, tetrahedron
from rigid.gjk import distance, penetration
from rigid.scenes import ground
from rigid.world import World

rng = np.random.default_rng(7)


def random_orientation():
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


# The hull and the mass properties


def test_hull_of_a_cube_has_six_square_faces():
    c = Convex([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    assert len(c.faces) == 6 and all(len(f) == 4 for f in c.faces)


def test_interior_points_are_not_vertices():
    points = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)] + [(0, 0, 0), (0.5, 0.2, -0.1)]
    assert len(Convex(points).vertices) == 8


def test_convex_cube_matches_the_box_inertia():
    c = Convex([(x, y, z) for x in (-0.5, 0.5) for y in (-1, 1) for z in (-1.5, 1.5)])
    assert c.volume == pytest.approx(6.0)
    assert np.allclose(c.inertia(2.0), Box(half=(0.5, 1, 1.5)).inertia(2.0))


def test_regular_tetrahedron_volume_and_isotropic_inertia():
    t = tetrahedron(1.0)  # circumradius 1: edge a = sqrt(8/3), volume a^3 / (6 sqrt 2)
    a = np.sqrt(8 / 3)
    assert t.volume == pytest.approx(a**3 / (6 * np.sqrt(2)))
    inertia = t.inertia(1.0)
    assert np.allclose(inertia, np.eye(3) * a * a / 20)  # m a^2 / 20 about any axis
    assert np.allclose(t.vertices.mean(axis=0), 0)  # centred on the centre of mass


def test_off_centre_points_are_recentred():
    c = Convex([(x + 5, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    assert np.allclose(c.offset, [5, 0, 0])
    assert np.allclose(c.vertices.mean(axis=0), 0)


# GJK distance and EPA depth against the closed-form answers


def test_gjk_distance_between_separated_boxes():
    a = Body(Box(half=(1, 1, 1)), 1.0)
    b = Body(Box(half=(1, 1, 1)), 1.0, position=(3.5, 0.5, 0))
    d, pa, pb = distance(a, b)
    assert d == pytest.approx(1.5)
    assert pa[0] == pytest.approx(1.0) and pb[0] == pytest.approx(2.5)


def test_gjk_distance_corner_to_corner():
    a = Body(Box(half=(1, 1, 1)), 1.0)
    b = Body(Box(half=(1, 1, 1)), 1.0, position=(3, 3, 3))
    assert distance(a, b)[0] == pytest.approx(np.sqrt(3))


@pytest.mark.parametrize("trial", range(40))
def test_epa_depth_matches_the_separating_axis_test(trial):
    # For two boxes the minimum overlap over the 15 SAT axes is exactly the penetration depth.
    a = Body(Box(half=tuple(rng.uniform(0.3, 1.2, 3))), 1.0, orientation=random_orientation())
    b = Body(Box(half=tuple(rng.uniform(0.3, 1.2, 3))), 1.0, position=rng.normal(scale=0.6, size=3),
             orientation=random_orientation())
    sat = min(o for _, o, _, _ in box_box_axes(a, b))
    if sat <= 1e-3:
        d, _, _ = distance(a, b)
        # Apart: GJK's distance is positive. SAT's best overlap only bounds it from above.
        assert d >= -sat - 1e-9 if sat < 0 else d == pytest.approx(0, abs=1e-6)
        return
    depth, normal, _, _ = penetration(a, b)
    assert depth == pytest.approx(sat, abs=1e-6)
    # Moving b by depth along the normal leaves the boxes just touching.
    b.position = b.position + normal * (depth + 1e-6)
    assert distance(a, b)[0] == pytest.approx(0, abs=1e-5)


def test_sphere_against_box_agrees_with_the_closed_form_routine():
    box = Body(Box(half=(1, 0.5, 0.7)), 1.0, orientation=random_orientation())
    for _ in range(20):
        ball = Body(Sphere(0.4), 1.0, position=rng.normal(scale=1.0, size=3))
        exact = box_sphere(box, ball, margin=0.0)
        general = collide(box, ball, 0.0, method="gjk")
        if exact:
            assert len(general) == 1
            assert general[0].depth == pytest.approx(exact[0].depth, abs=1e-6)
            assert np.allclose(general[0].normal, exact[0].normal, atol=1e-5)
        else:
            assert not general


# Contact manifolds and behaviour in the world


def test_a_tetrahedron_face_down_on_the_ground_gets_three_contacts():
    w = World()
    floor = ground(w)
    t = tetrahedron(0.5)
    flat = t.rest_on_face()  # orientation putting a face down
    lowest = min((quat.rotate(flat, v))[1] for v in t.vertices)
    body = w.add(Body(t, 1.0, position=(0, -lowest - 0.001, 0), orientation=flat))
    contacts = collide(floor, body, 0.02)
    assert len(contacts) == 3
    assert all(c.depth == pytest.approx(0.001, abs=1e-6) for c in contacts)


@pytest.mark.parametrize("make", [tetrahedron, octahedron, icosahedron, lambda r: prism(6, r, 0.3)])
def test_polyhedra_dropped_on_the_ground_come_to_rest_on_a_face(make):
    w = World(dt=1 / 120)
    ground(w)
    shape = make(0.5)
    body = w.add(Body(shape, 1.0, position=(0, 1.5, 0), orientation=random_orientation(),
                      angular_velocity=(1, 2, 0.5)))
    for _ in range(round(5 / w.dt)):
        w.step()
    assert np.linalg.norm(body.velocity) < 0.01 and np.linalg.norm(body.angular_velocity) < 0.02
    lowest = min(quat.rotate(body.orientation, v)[1] + body.position[1] for v in shape.vertices)
    assert lowest == pytest.approx(0.0, abs=0.01)  # resting on the floor, not sunk into it
    # Several vertices sit on the floor: it lies on a face rather than balancing on a point.
    touching = sum(abs(quat.rotate(body.orientation, v)[1] + body.position[1]) < 0.01 for v in shape.vertices)
    assert touching >= 3


def test_a_stack_of_hexagonal_prisms_stands():
    w = World(dt=1 / 120, iterations=20)
    ground(w)
    disc = prism(6, 0.5, 0.25)
    stack = [w.add(Body(disc, 1.0, position=(0, 0.125 + 0.25 * i, 0))) for i in range(5)]
    start = [b.position.copy() for b in stack]
    for _ in range(round(4 / w.dt)):
        w.step()
    assert max(np.linalg.norm(b.position - p) for b, p in zip(stack, start)) < 0.01


def test_momentum_is_conserved_between_two_free_polyhedra():
    w = World(gravity=(0, 0, 0))
    a = w.add(Body(icosahedron(0.5), 2.0, position=(-1, 0, 0), velocity=(3, 0.2, 0), angular_velocity=(0, 1, 2),
                   restitution=0.5))
    b = w.add(Body(octahedron(0.5), 1.0, position=(1, 0.1, 0.05), orientation=random_orientation(),
                   restitution=0.5))
    p0 = a.mass * a.velocity + b.mass * b.velocity
    for _ in range(120):
        w.step()
    assert np.allclose(a.mass * a.velocity + b.mass * b.velocity, p0, atol=1e-9)
    assert b.velocity[0] > 0.5  # they did collide

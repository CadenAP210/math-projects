import numpy as np
import pytest

from rigid import quat
from rigid.body import Body, Box, Sphere
from rigid.collision import collide

UP = np.array([0.0, 1.0, 0.0])


def floor():
    return Body(Box(half=(5.0, 0.5, 5.0)), mass=0.0, position=(0, -0.5, 0))  # top face at y = 0


def test_spheres_overlapping_and_apart():
    a = Body(Sphere(1.0), 1.0, position=(0, 0, 0))
    b = Body(Sphere(0.5), 1.0, position=(1.4, 0, 0))
    (c,) = collide(a, b)
    assert np.allclose(c.normal, [1, 0, 0])  # from a toward b
    assert c.depth == pytest.approx(0.1)
    assert np.allclose(c.point, [0.95, 0, 0])  # halfway through the overlap
    b.position = np.array([1.6, 0, 0])
    assert collide(a, b) == []


def test_sphere_resting_on_floor():
    ball = Body(Sphere(0.5), 1.0, position=(1.0, 0.48, 2.0))
    (c,) = collide(floor(), ball)
    assert np.allclose(c.normal, UP)
    assert c.depth == pytest.approx(0.02)
    assert c.point[1] == pytest.approx(-0.01)
    (c,) = collide(ball, floor())
    assert np.allclose(c.normal, -UP)


def test_sphere_center_inside_box_is_pushed_out_the_nearest_face():
    ball = Body(Sphere(0.2), 1.0, position=(0, -0.1, 0))
    (c,) = collide(floor(), ball)
    assert np.allclose(c.normal, UP)
    assert c.depth == pytest.approx(0.3)


def test_box_flat_on_floor_gives_four_corner_contacts():
    box = Body(Box(half=(0.5, 0.5, 0.5)), 1.0, position=(0, 0.49, 0))
    contacts = collide(floor(), box)
    assert len(contacts) == 4
    for c in contacts:
        assert np.allclose(c.normal, UP)
        assert c.depth == pytest.approx(0.01)
    xs = sorted({round(c.point[0], 6) for c in contacts})
    assert xs == pytest.approx([-0.5, 0.5])


def test_box_turned_about_the_vertical_still_has_four_contacts():
    box = Body(Box(half=(0.5, 0.5, 0.5)), 1.0, position=(0, 0.49, 0),
               orientation=quat.from_axis_angle(UP, np.pi / 5))
    assert len(collide(floor(), box)) == 4


def test_box_on_its_edge_gives_two_contacts():
    h = 0.5 * np.sqrt(2)
    box = Body(Box(half=(0.5, 0.5, 0.5)), 1.0, position=(0, h - 0.01, 0),
               orientation=quat.from_axis_angle([0, 0, 1], np.pi / 4))
    contacts = collide(floor(), box)
    assert len(contacts) == 2
    assert all(c.depth == pytest.approx(0.01) for c in contacts)
    assert sorted(c.point[2] for c in contacts) == pytest.approx([-0.5, 0.5])


def test_crossed_edges_give_one_contact_along_the_edge_cross_product():
    # Two boxes balanced on edges, one turned 90 degrees: edge meets edge in a cross.
    tilt = quat.from_axis_angle([1, 0, 0], np.pi / 4)
    a = Body(Box(half=(1, 0.5, 0.5)), 1.0, position=(0, 0, 0), orientation=tilt)
    twist = quat.multiply(quat.from_axis_angle([0, 0, 1], np.pi / 4), quat.from_axis_angle(UP, np.pi / 2))
    gap = 2 * 0.5 * np.sqrt(2)
    b = Body(Box(half=(1, 0.5, 0.5)), 1.0, position=(0, gap - 0.02, 0), orientation=twist)
    (c,) = collide(a, b)
    assert np.allclose(c.normal, UP, atol=1e-9)
    assert c.depth == pytest.approx(0.02)
    assert np.allclose(c.point, [0, gap / 2 - 0.01, 0], atol=1e-9)


def test_diamond_edge_against_a_face():
    # b is turned 45 degrees about z, so it meets a's +x face with an edge running along z.
    a = Body(Box(half=(0.5, 0.5, 0.5)), 1.0)
    b = Body(Box(half=(0.5, 0.5, 0.5)), 1.0, position=(0.5 + 0.5 * np.sqrt(2) + 0.02, 0, 0),
             orientation=quat.from_axis_angle([0, 0, 1], np.pi / 4))
    assert collide(a, b) == []
    b.position = b.position - [0.04, 0, 0]
    contacts = collide(a, b)
    assert len(contacts) == 2
    assert all(np.allclose(c.normal, [1, 0, 0]) and c.depth == pytest.approx(0.02) for c in contacts)
    assert sorted(c.point[2] for c in contacts) == pytest.approx([-0.5, 0.5])


def test_crossed_edges_just_apart_are_separated_only_by_an_edge_axis():
    # The crossed pair from above, lifted 2 cm: every face axis still overlaps,
    # so only a cross-product axis proves they don't touch.
    tilt = quat.from_axis_angle([1, 0, 0], np.pi / 4)
    a = Body(Box(half=(1, 0.5, 0.5)), 1.0, orientation=tilt)
    twist = quat.multiply(quat.from_axis_angle([0, 0, 1], np.pi / 4), quat.from_axis_angle(UP, np.pi / 2))
    b = Body(Box(half=(1, 0.5, 0.5)), 1.0, position=(0, np.sqrt(2) + 0.02, 0), orientation=twist)
    from rigid.collision import box_box_axes
    axes = box_box_axes(a, b)
    assert min(o for kind, o, _, _ in axes if kind == "face") > 0
    assert min(o for kind, o, _, _ in axes if kind == "edge") == pytest.approx(-0.02)
    assert collide(a, b) == []


def test_swapping_the_pair_flips_the_normal():
    rng = np.random.default_rng(3)
    for _ in range(25):
        a = Body(Box(half=(0.6, 0.4, 0.5)), 1.0, orientation=quat.normalize(rng.normal(size=4)))
        b = Body(Box(half=(0.5, 0.5, 0.3)), 1.0, position=rng.uniform(-0.8, 0.8, 3),
                 orientation=quat.normalize(rng.normal(size=4)))
        ab, ba = collide(a, b), collide(b, a)
        assert bool(ab) == bool(ba)
        if ab:
            assert np.allclose(ab[0].normal, -ba[0].normal)
            assert max(c.depth for c in ab) == pytest.approx(max(c.depth for c in ba), rel=1e-6)

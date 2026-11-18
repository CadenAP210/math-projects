import numpy as np
import pytest

from rigid import quat
from rigid.body import Body, Box, Sphere

RNG = np.random.default_rng(7)


def random_unit_quat():
    q = RNG.normal(size=4)
    return q / np.linalg.norm(q)


def test_quaternion_rotation_matches_its_matrix():
    for _ in range(20):
        q = random_unit_quat()
        v = RNG.normal(size=3)
        assert np.allclose(quat.rotate(q, v), quat.to_matrix(q) @ v)
        r = quat.to_matrix(q)
        assert np.allclose(r @ r.T, np.eye(3)) and np.linalg.det(r) == pytest.approx(1.0)


def test_quaternion_product_composes_rotations():
    a, b = random_unit_quat(), random_unit_quat()
    v = RNG.normal(size=3)
    assert np.allclose(quat.rotate(quat.multiply(a, b), v), quat.rotate(a, quat.rotate(b, v)))
    assert np.allclose(quat.multiply(a, quat.conjugate(a)), [1, 0, 0, 0])


def test_axis_angle_quarter_turn():
    q = quat.from_axis_angle([0, 0, 1], np.pi / 2)
    assert np.allclose(quat.rotate(q, [1, 0, 0]), [0, 1, 0])


def test_inertia_of_shapes():
    box = Box(half=(1.0, 2.0, 3.0))
    m = 6.0
    ix, iy, iz = np.diag(box.inertia(m))
    assert ix == pytest.approx(m / 3 * (4 + 9))  # m/12 (b^2 + c^2) with full sides 4 and 6
    assert iz == pytest.approx(m / 3 * (1 + 4))
    assert np.diag(Sphere(radius=2.0).inertia(5.0)) == pytest.approx([8.0] * 3)


def test_world_inertia_rotates_with_the_body():
    body = Body(Box(half=(0.5, 1.0, 2.0)), mass=1.0, orientation=quat.from_axis_angle([0, 0, 1], np.pi / 2))
    world = body.inertia_world()
    # A quarter turn about z swaps the x and y principal moments.
    assert world[0, 0] == pytest.approx(body.inertia_body[1, 1])
    assert world[1, 1] == pytest.approx(body.inertia_body[0, 0])


def spinning_box(axis, rate=5.0, wobble=0.01):
    body = Body(Box(half=(0.2, 0.5, 1.0)), mass=1.0)  # principal moments Ix > Iy > Iz
    w = np.full(3, wobble)
    w[axis] = rate
    body.angular_velocity = w
    return body


def run(body, seconds, dt=1 / 240):
    history = []
    for _ in range(int(seconds / dt)):
        body.integrate_velocity(dt, gravity=np.zeros(3))
        body.integrate_position(dt)
        history.append(body.angular_velocity_body())
    return np.array(history)


def test_free_rotation_conserves_energy_and_angular_momentum():
    # The hardest case: tumbling about the unstable middle axis, flipping over and over.
    body = spinning_box(axis=1, rate=5.0, wobble=0.3)
    l0 = body.angular_momentum()
    e0 = body.kinetic_energy()
    run(body, seconds=10)
    assert body.kinetic_energy() == pytest.approx(e0, rel=1e-6)  # exact for the midpoint rule
    assert np.linalg.norm(body.angular_momentum()) == pytest.approx(np.linalg.norm(l0), rel=1e-6)
    # Its direction in the world drifts only through the orientation update, O(dt^2).
    assert np.allclose(body.angular_momentum(), l0, atol=0.01 * np.linalg.norm(l0))
    assert np.linalg.norm(body.orientation) == pytest.approx(1.0)


def test_intermediate_axis_flips_but_major_and_minor_axes_are_stable():
    # The tennis-racket (Dzhanibekov) effect falls out of omega x (I omega).
    major = run(spinning_box(axis=0), seconds=8)
    minor = run(spinning_box(axis=2), seconds=8)
    middle = run(spinning_box(axis=1), seconds=8)
    assert major[:, 0].min() > 4.9
    assert minor[:, 2].min() > 4.9
    assert middle[:, 1].min() < -4.0  # it turns over


def test_free_fall_is_a_parabola():
    body = Body(Sphere(radius=0.5), mass=2.0, position=(0, 10, 0), velocity=(1, 0, 0))
    dt = 1 / 120
    for _ in range(120):
        body.integrate_velocity(dt, gravity=np.array([0, -9.81, 0]))
        body.integrate_position(dt)
    # Semi-implicit Euler lands within one step's worth of the exact parabola.
    assert body.position[0] == pytest.approx(1.0)
    assert body.position[1] == pytest.approx(10 - 0.5 * 9.81, abs=9.81 * dt)


def test_static_bodies_never_move():
    floor = Body(Box(half=(5, 0.5, 5)), mass=0.0)
    floor.integrate_velocity(0.1, gravity=np.array([0, -9.81, 0]))
    floor.integrate_position(0.1)
    assert floor.inv_mass == 0 and np.allclose(floor.position, 0) and np.allclose(floor.velocity, 0)

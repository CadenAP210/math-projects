import numpy as np
import pytest

from rigid import quat
from rigid.body import Body, Box, Sphere
from rigid.world import World

G = 9.81


def floor(angle=0.0, friction=0.5):
    q = quat.from_axis_angle([0, 0, 1], angle)
    top = np.array([0.0, -0.5, 0.0])
    return Body(Box(half=(20.0, 0.5, 20.0)), mass=0.0, position=quat.rotate(q, top), orientation=q,
                friction=friction, name="floor")


def run(world, seconds):
    for _ in range(round(seconds / world.dt)):
        world.step()


def test_box_resting_on_the_floor_stays_put():
    w = World()
    w.add(floor())
    box = w.add(Body(Box(half=(0.5, 0.5, 0.5)), 1.0, position=(0, 0.5, 0)))
    run(w, 3)
    assert abs(box.position[1] - 0.5) < 0.01  # sinks no further than the slop
    assert np.linalg.norm(box.velocity) < 1e-3 and np.linalg.norm(box.angular_velocity) < 1e-3
    assert abs(box.position[0]) < 1e-6 and abs(box.position[2]) < 1e-6


def test_ball_bounces_back_at_the_restitution_times_its_impact_speed():
    w = World()
    w.add(floor())
    ball = w.add(Body(Sphere(0.25), 1.0, position=(0, 2.0, 0), restitution=0.6))
    impact = np.sqrt(2 * G * 1.75)
    peak_after = 0.0
    hit = False
    for _ in range(round(2.0 / w.dt)):
        w.step()
        if ball.velocity[1] > 0:
            hit = True
        if hit:
            peak_after = max(peak_after, ball.velocity[1])
            if ball.velocity[1] < 0:
                break
    assert peak_after == pytest.approx(0.6 * impact, rel=0.03)


@pytest.mark.parametrize("mu, slides", [(0.7, False), (0.3, True)])
def test_box_on_a_30_degree_slope(mu, slides):
    angle = np.radians(30)
    w = World()
    w.add(floor(angle, friction=mu))
    q = quat.from_axis_angle([0, 0, 1], angle)
    start = quat.rotate(q, [0.0, 0.5, 0.0])
    box = w.add(Body(Box(half=(0.5, 0.5, 0.5)), 1.0, position=start, orientation=q, friction=mu))
    run(w, 1.0)
    down = quat.rotate(q, [-1.0, 0.0, 0.0])
    speed = box.velocity @ down
    if slides:
        # Combined friction is sqrt(mu * mu) = mu: a = g (sin - mu cos).
        expected = G * (np.sin(angle) - mu * np.cos(angle)) * 1.0
        assert speed == pytest.approx(expected, rel=0.05)
        assert np.linalg.norm(box.angular_velocity) < 0.05  # slides, doesn't tumble
    else:
        assert abs(speed) < 1e-3


def stack(n, warm=True, iterations=12):
    w = World(warm_start=warm, iterations=iterations)
    w.add(floor())
    boxes = [w.add(Body(Box(half=(0.5, 0.5, 0.5)), 1.0, position=(0, 0.5 + i, 0))) for i in range(n)]
    return w, boxes


def test_a_stack_of_eight_boxes_stands():
    # Gauss-Seidel needs more sweeps the taller the stack: 4 boxes are still at 12, 8 need ~30.
    w, boxes = stack(8, iterations=30)
    run(w, 5)
    top = boxes[-1]
    assert abs(top.position[0]) < 0.01 and abs(top.position[2]) < 0.01
    assert top.position[1] == pytest.approx(7.5, abs=0.05)
    assert max(np.linalg.norm(b.velocity) for b in boxes) < 0.01


def test_momentum_is_conserved_in_a_collision_between_free_bodies():
    w = World(gravity=(0, 0, 0))
    a = w.add(Body(Box(half=(0.5, 0.3, 0.4)), 2.0, position=(-1.5, 0.1, 0), velocity=(3, 0, 0),
                   orientation=quat.from_axis_angle([1, 1, 0], 0.4)))
    b = w.add(Body(Sphere(0.4), 1.0, position=(1.0, 0, 0.2), velocity=(-1, 0.2, 0), restitution=0.5))
    p0 = a.mass * a.velocity + b.mass * b.velocity
    l0 = sum(x.mass * np.cross(x.position, x.velocity) + x.angular_momentum() for x in (a, b))
    run(w, 1.5)
    assert w.contacts_seen > 0
    assert np.allclose(a.mass * a.velocity + b.mass * b.velocity, p0, atol=1e-9)
    l1 = sum(x.mass * np.cross(x.position, x.velocity) + x.angular_momentum() for x in (a, b))
    # Contact impulses are equal and opposite at one point, so they conserve L exactly. The
    # step as a whole doesn't quite: the orientation update is first order, and in a bounce the
    # positions move with the time-of-impact velocity while the kept velocity is the bounce.
    assert np.linalg.norm(l1 - l0) < 1e-2 * np.linalg.norm(l0)


def test_bodies_inside_the_speculative_margin_are_not_glued_together():
    w = World(gravity=(0, 0, 0))
    a = w.add(Body(Sphere(0.5), 1.0, position=(0, 0, 0), velocity=(1, 0, 0), restitution=1.0))
    b = w.add(Body(Sphere(0.5), 1.0, position=(1.01, 0, 0), restitution=1.0))
    w.step()
    assert len(w.contacts) == 1 and w.contacts[0].depth < 0  # speculative
    assert a.velocity[0] == pytest.approx(1.0) and b.velocity[0] == pytest.approx(0.0)


def test_a_bounce_inside_a_step_lands_at_the_true_position():
    # A ball 1 mm from a wall at 2 m/s: it touches after 0.5 ms and leaves at 2 m/s.
    w = World(gravity=(0, 0, 0), dt=1 / 120)
    wall = w.add(Body(Box(half=(0.5, 2, 2)), mass=0.0, position=(1.0, 0, 0)))
    ball = w.add(Body(Sphere(0.25), 1.0, position=(0.5 - 0.25 - 0.001, 0, 0), velocity=(2, 0, 0),
                      restitution=1.0, friction=0.0))
    w.step()
    assert ball.velocity[0] == pytest.approx(-2.0)
    tau = 0.001 / 2.0
    expected = 0.25 - 2.0 * (w.dt - tau)  # contact at x = 0.25, then back out for the rest of the step
    assert ball.position[0] == pytest.approx(expected, abs=1e-9)
    assert wall.position[0] == 1.0


def test_newtons_cradle_passes_the_momentum_down_the_line():
    # The gap must exceed one step's travel (1/600 s at 1 m/s is 1.7 mm). Closer than that,
    # the speculative contact on the next pair caps its approach during the same step and
    # the collisions are no longer pairwise; some momentum leaks down the line early.
    w = World(gravity=(0, 0, 0), dt=1 / 600)
    gap = 0.005
    balls = [w.add(Body(Sphere(0.5), 1.0, position=(i * (1 + gap), 0, 0), restitution=1.0, friction=0.0))
             for i in range(5)]
    balls[0].velocity = np.array([1.0, 0, 0])
    run(w, 0.5)
    speeds = [b.velocity[0] for b in balls]
    assert speeds[-1] == pytest.approx(1.0, abs=0.02)
    assert max(abs(s) for s in speeds[:-1]) < 0.02
    assert sum(speeds) == pytest.approx(1.0, abs=1e-9)  # momentum, exactly

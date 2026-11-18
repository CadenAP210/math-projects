import numpy as np
import pytest

from rigid import quat
from rigid.body import Body, Box, Sphere
from rigid.joints import DistanceJoint, HingeJoint
from rigid.world import World

G = 9.81


def anchor(position=(0, 0, 0)):
    return Body(Sphere(0.05), mass=0.0, position=position, name="anchor")


def periods(times):
    """Average spacing of upward zero crossings."""
    return float(np.mean(np.diff(times)))


def test_distance_joint_pendulum_keeps_its_length_and_period():
    w = World(dt=1 / 240)
    top = w.add(anchor((0, 2, 0)))
    bob = w.add(Body(Sphere(0.05), 1.0, position=(0.2, 2 - np.sqrt(1 - 0.04), 0)))  # 1 m, ~11.5 degrees
    w.add_joint(DistanceJoint(top, bob, length=1.0))
    crossings, prev = [], bob.position[0]
    lengths = []
    for _ in range(round(8 / w.dt)):
        w.step()
        x = bob.position[0]
        if prev < 0 <= x:
            crossings.append(w.time)
        prev = x
        lengths.append(np.linalg.norm(bob.position - top.position))
    assert max(abs(l - 1.0) for l in lengths) < 0.005
    # Small-angle period 2 pi sqrt(L/g), corrected for amplitude theta0 by (1 + theta0^2/16).
    theta0 = np.arcsin(0.2)
    expected = 2 * np.pi * np.sqrt(1.0 / G) * (1 + theta0**2 / 16)
    assert periods(crossings) == pytest.approx(expected, rel=0.01)


def test_hinged_bar_swings_as_a_physical_pendulum_about_its_axis():
    w = World(dt=1 / 240, gravity=(0, -G, 0))
    pivot = w.add(anchor((0, 2, 0)))
    # A 1 m bar hanging from its end, hinged about z, pulled 10 degrees aside.
    tilt = quat.from_axis_angle([0, 0, 1], np.radians(10))
    centre = np.array([0, 2, 0]) + quat.rotate(tilt, [0, -0.5, 0])
    bar = w.add(Body(Box(half=(0.05, 0.5, 0.05)), 1.0, position=centre, orientation=tilt))
    w.add_joint(HingeJoint(pivot, bar, point=(0, 2, 0), axis=(0, 0, 1)))
    crossings, prev = [], bar.position[0]
    worst_axis, worst_gap = 0.0, 0.0
    for _ in range(round(8 / w.dt)):
        w.step()
        x = bar.position[0]
        if prev < 0 <= x:
            crossings.append(w.time)
        prev = x
        tip = bar.position + quat.rotate(bar.orientation, [0, 0.5, 0])
        worst_gap = max(worst_gap, np.linalg.norm(tip - pivot.position))
        z = quat.rotate(bar.orientation, [0, 0, 1])
        worst_axis = max(worst_axis, np.degrees(np.arccos(min(1.0, z[2]))))
    assert worst_gap < 0.005 and worst_axis < 0.5
    # I about the pivot = m/12 (L^2 + w^2) + m d^2, with d = L/2: T = 2 pi sqrt(I / (m g d)).
    inertia = 1.0 / 12 * (1.0**2 + 0.1**2) + 0.25
    expected = 2 * np.pi * np.sqrt(inertia / (1.0 * G * 0.5)) * (1 + np.radians(10) ** 2 / 16)
    assert periods(crossings) == pytest.approx(expected, rel=0.01)


def test_hinge_resists_twisting_off_its_axis():
    w = World(dt=1 / 240, gravity=(0, 0, 0))
    base = w.add(Body(Box(half=(0.5, 0.5, 0.5)), mass=0.0))
    door = w.add(Body(Box(half=(0.5, 1.0, 0.05)), 1.0, position=(0.5, 0, 0.6)))
    w.add_joint(HingeJoint(base, door, point=(0, 0, 0.6), axis=(0, 1, 0)))
    door.angular_velocity = np.array([2.0, 1.0, 2.0])  # mostly off-axis
    for _ in range(240):
        w.step()
    w_body = door.angular_velocity
    assert abs(w_body[0]) < 1e-3 and abs(w_body[2]) < 1e-3  # only the hinge axis survives
    # The hinge's impulses act through its axis, so angular momentum about that axis is kept:
    # I_com * 1.0 (the spin about y at the start) = (I_com + m d^2) * w', with d = 0.5 m.
    i_com = 1.0 / 12 * (1.0**2 + 0.1**2)
    assert w_body[1] == pytest.approx(i_com * 1.0 / (i_com + 0.25), rel=0.03)


def test_hanging_newtons_cradle():
    # Five balls on pairs of strings (a V from two anchors keeps each in its plane).
    w = World(dt=1 / 600)
    r, gap, length = 0.1, 0.005, 1.0  # gap > one step of travel at impact (1.3 m/s * dt = 2.2 mm)
    balls = []
    for i in range(5):
        x = i * (2 * r + gap)
        ball = w.add(Body(Sphere(r), 0.2, position=(x, 0, 0), restitution=1.0, friction=0.0))
        for z in (-0.3, 0.3):
            top = w.add(anchor((x, np.sqrt(length**2 - 0.09), z)))
            w.add_joint(DistanceJoint(top, ball, length=length))
        balls.append(ball)
    # Lift the first ball and let it go.
    first = balls[0]
    swing = np.radians(25)
    hang = np.sqrt(length**2 - 0.09)
    first.position = np.array([-hang * np.sin(swing), hang - hang * np.cos(swing), 0.0])
    peak = 0.0
    for _ in range(round(1.2 / w.dt)):
        w.step()
        peak = max(peak, balls[-1].velocity[0])
    impact = np.sqrt(2 * G * hang * (1 - np.cos(swing)))
    assert peak == pytest.approx(impact, rel=0.05)
    assert max(abs(b.velocity[0]) for b in balls[:3]) < 0.05 * impact

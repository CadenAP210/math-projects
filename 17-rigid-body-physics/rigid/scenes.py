"""Ready-made worlds, shared by the analysis script, the tests and the web page."""

from __future__ import annotations

import numpy as np

from rigid import quat
from rigid.body import Body, Box, Sphere
from rigid.joints import DistanceJoint, HingeJoint
from rigid.world import World

G = 9.81


def ground(world: World, size: float = 20.0, friction: float = 0.6) -> Body:
    return world.add(Body(Box(half=(size, 0.5, size)), mass=0.0, position=(0, -0.5, 0), friction=friction,
                          name="ground"))


def pyramid(levels: int = 5, iterations: int = 12, dt: float = 1 / 120) -> World:
    w = World(dt=dt, iterations=iterations)
    ground(w)
    for row in range(levels):
        for k in range(levels - row):
            x = (k - (levels - row - 1) / 2) * 1.0
            w.add(Body(Box(half=(0.5, 0.5, 0.5)), 1.0, position=(x, 0.5 + row, 0), name="box"))
    return w


def tower(height: int = 8, iterations: int = 30, dt: float = 1 / 120) -> World:
    w = World(dt=dt, iterations=iterations)
    ground(w)
    for i in range(height):
        w.add(Body(Box(half=(0.5, 0.5, 0.5)), 1.0, position=(0, 0.5 + i, 0), name="box"))
    return w


def cradle(balls: int = 5, lifted: int = 1, swing_degrees: float = 30.0, dt: float = 1 / 600, gap: float = 0.005) -> World:
    """Balls hung from pairs of strings in a V, which keeps each swinging in one plane."""
    w = World(dt=dt)
    radius, length, spread = 0.1, 1.0, 0.3
    hang = float(np.sqrt(length**2 - spread**2))
    swing = np.radians(swing_degrees)
    for i in range(balls):
        x = i * (2 * radius + gap)
        position = np.array([x, 0.0, 0.0])
        if i < lifted:
            position = np.array([x - hang * np.sin(swing), hang * (1 - np.cos(swing)), 0.0])
        ball = w.add(Body(Sphere(radius), 0.2, position=position, restitution=1.0, friction=0.0, name="ball"))
        for z in (-spread, spread):
            top = w.add(Body(Sphere(0.02), 0.0, position=(x, hang, z), name="anchor"))
            w.add_joint(DistanceJoint(top, ball, length=length))
    return w


def dominoes(count: int = 16, dt: float = 1 / 120) -> World:
    w = World(dt=dt, iterations=12)
    ground(w)
    for i in range(count):
        w.add(Body(Box(half=(0.08, 0.5, 0.25)), 0.5, position=(i * 0.6, 0.5, 0), friction=0.4, name="domino"))
    tip(w.bodies[1], rate=2.0)
    return w


def tip(domino: Body, rate: float) -> None:
    """Start a domino rotating about its front bottom edge, as a finger push would.

    Rotating about the centre of mass instead drives the back corner into the floor and the
    contact cancels it. About the edge, v_com = w x (x_com - pivot). Tipping needs the
    kinetic energy 1/2 I_pivot w^2 to exceed m g (sqrt(h^2 + t^2) - h): 2 rad/s is plenty.
    """
    half = np.asarray(domino.shape.half)
    pivot = domino.position + np.array([half[0], -half[1], 0.0])
    omega = np.array([0.0, 0.0, -rate])
    domino.angular_velocity = omega
    domino.velocity = np.cross(omega, domino.position - pivot)


def _slack_chain(count: int, link: float, span: float) -> np.ndarray:
    """count + 1 points, link apart, hanging between (-span/2, 0) and (span/2, 0) along a parabola.

    Marches equal chords along y = -s (1 - (2x/span)^2) and bisects on the sag s until the
    last chord lands on the far end. The chain is longer than the span, so it can sag.
    """
    def march(sag):
        points = [np.array([-span / 2, 0.0])]
        for _ in range(count):
            p = points[-1]
            lo, hi = p[0], p[0] + link
            for _ in range(60):  # the next point on the curve exactly one link away
                x = 0.5 * (lo + hi)
                q = np.array([x, -sag * (1 - (2 * x / span) ** 2)])
                if np.linalg.norm(q - p) < link:
                    lo = x
                else:
                    hi = x
            points.append(q)
        return np.array(points)

    lo, hi = 0.0, span
    for _ in range(60):
        sag = 0.5 * (lo + hi)
        if march(sag)[-1, 0] > span / 2:
            lo = sag
        else:
            hi = sag
    return march(0.5 * (lo + hi))


def bridge(planks: int = 12, dt: float = 1 / 120) -> World:
    """Planks hinged end to end between two posts, with some slack, and boxes dropped on top."""
    w = World(dt=dt, iterations=16)
    ground(w)
    width, gap, deck = 0.6, 0.02, 3.0
    link = width + gap
    span = 0.9 * planks * link  # 10% of slack
    left = w.add(Body(Box(half=(0.3, 1.5, 1.0)), 0.0, position=(-span / 2 - 0.3, 1.5, 0), name="post"))
    right = w.add(Body(Box(half=(0.3, 1.5, 1.0)), 0.0, position=(span / 2 + 0.3, 1.5, 0), name="post"))
    points = _slack_chain(planks, link, span)
    prev = left
    for i in range(planks):
        (x0, y0), (x1, y1) = points[i], points[i + 1]
        angle = float(np.arctan2(y1 - y0, x1 - x0))
        centre = (0.5 * (x0 + x1), deck + 0.5 * (y0 + y1), 0.0)
        plank = w.add(Body(Box(half=(width / 2, 0.05, 0.9)), 0.5, position=centre,
                           orientation=quat.from_axis_angle([0, 0, 1], angle), friction=0.8, name="plank"))
        w.add_joint(HingeJoint(prev, plank, point=(x0, deck + y0, 0), axis=(0, 0, 1)))
        prev = plank
    w.add_joint(HingeJoint(prev, right, point=(points[-1][0], deck + points[-1][1], 0), axis=(0, 0, 1)))
    for i, x in enumerate((-1.2, 0.3, 1.5)):
        w.add(Body(Box(half=(0.3, 0.3, 0.3)), 1.0, position=(x, deck + 1.0 + 0.8 * i, 0), friction=0.8, name="box"))
    return w


def spinning_box(axis: int = 1, rate: float = 5.0, wobble: float = 0.05) -> World:
    """The tennis-racket theorem: spin a box about each principal axis in zero gravity."""
    w = World(gravity=(0, 0, 0), dt=1 / 240)
    spin = np.full(3, wobble)
    spin[axis] = rate
    w.add(Body(Box(half=(0.2, 0.5, 1.0)), 1.0, position=(0, 2, 0), angular_velocity=spin, name="box"))
    return w


def polyhedra(count: int = 14, seed: int = 3, dt: float = 1 / 60) -> World:
    """A heap of convex shapes tipped out of the air, handled entirely by GJK and EPA."""
    from rigid.convex import icosahedron, octahedron, prism, tetrahedron

    rng = np.random.default_rng(seed)
    w = World(dt=dt, iterations=12)
    ground(w)
    makers = [lambda: tetrahedron(0.45), lambda: octahedron(0.4), lambda: icosahedron(0.38),
              lambda: prism(6, 0.35, 0.3), lambda: prism(3, 0.4, 0.5), lambda: prism(5, 0.3, 0.6)]
    for i in range(count):
        shape = makers[i % len(makers)]()
        q = rng.normal(size=4)
        position = (rng.uniform(-1.2, 1.2), 1.0 + 0.55 * i, rng.uniform(-0.4, 0.4))
        w.add(Body(shape, 1.0, position=position, orientation=q / np.linalg.norm(q),
                   angular_velocity=rng.normal(scale=1.5, size=3), friction=0.6, name=shape.name))
    return w


SCENES = {
    "pyramid": pyramid,
    "tower": tower,
    "cradle": cradle,
    "dominoes": dominoes,
    "bridge": bridge,
    "spin": spinning_box,
    "polyhedra": polyhedra,
}

"""Browser endpoints for the physics engine. Called through dispatch(name, json_args).

The page loads a scene, then asks for frames in batches: advance() steps the world and
returns every body's position and orientation per frame as flat lists, which the page
draws. Pokes (a fling, a thrown ball) and solver settings apply between batches.
"""

from __future__ import annotations

import json
import time

import numpy as np

from rigid.body import Body, Box, Sphere
from rigid.convex import Convex, icosahedron, octahedron, prism, tetrahedron
from rigid.scenes import SCENES

THROWABLE = [lambda: tetrahedron(0.4), lambda: octahedron(0.38), lambda: icosahedron(0.35), lambda: prism(6, 0.32, 0.3)]

STATE: dict = {}


def _describe(body: Body) -> dict:
    shape = body.shape
    if isinstance(shape, Box):
        geometry = {"kind": "box", "half": [float(x) for x in shape.half]}
    elif isinstance(shape, Convex):
        geometry = {"kind": "convex", "vertices": [[round(float(x), 5) for x in v] for v in shape.vertices],
                    "faces": shape.faces}
    else:
        geometry = {"kind": "sphere", "radius": float(shape.radius)}
    return {**geometry, "name": body.name, "static": body.static, "mass": float(body.mass)}


def _frame(world) -> list[float]:
    out = []
    for b in world.bodies:
        out.extend(round(float(x), 5) for x in b.position)
        out.extend(round(float(x), 5) for x in b.orientation)
    return out


def _stats(world) -> dict:
    g = -world.gravity[1]
    moving = [b for b in world.bodies if not b.static]
    kinetic = sum(b.kinetic_energy() for b in moving)
    potential = sum(b.mass * g * float(b.position[1]) for b in moving)
    momentum = sum((b.mass * b.velocity for b in moving), np.zeros(3))
    angular = sum((b.angular_momentum() + b.mass * np.cross(b.position, b.velocity) for b in moving), np.zeros(3))
    spin = [float(x) for x in moving[0].angular_velocity_body()] if len(moving) == 1 else None
    return {"time": round(world.time, 4), "kinetic": kinetic, "potential": potential,
            "momentum": [float(x) for x in momentum], "angular": [float(x) for x in angular],
            "contacts": len(world.contacts), "spin": spin,
            "fastest": max((float(np.linalg.norm(b.velocity)) for b in moving), default=0.0)}


def load(scene: str, options: dict | None = None) -> dict:
    world = SCENES[scene](**(options or {}))
    STATE.update(world=world, scene=scene)
    return {"bodies": [_describe(b) for b in world.bodies], "dt": world.dt,
            "iterations": world.iterations, "warm_start": world.warm_start,
            "joints": [[world.bodies.index(j.a), world.bodies.index(j.b)] for j in world.joints],
            "frame": _frame(world), "stats": _stats(world)}


def advance(frames: int, steps_per_frame: int) -> dict:
    """Step the world, keeping one frame every steps_per_frame steps. Reports the time it took."""
    world = STATE["world"]
    tick = time.perf_counter()
    out = []
    for _ in range(frames):
        for _ in range(steps_per_frame):
            world.step()
        out.append(_frame(world))
    elapsed = time.perf_counter() - tick
    return {"frames": out, "stats": _stats(world), "ms_per_step": 1000 * elapsed / (frames * steps_per_frame)}


def settings(iterations: int | None = None, warm_start: bool | None = None, gyro: str | None = None) -> dict:
    world = STATE["world"]
    if iterations is not None:
        world.iterations = int(iterations)
    if warm_start is not None:
        world.warm_start = bool(warm_start)
    if gyro is not None:
        for b in world.bodies:
            b.gyro = gyro
    return {"iterations": world.iterations, "warm_start": world.warm_start}


def fling(index: int, point: list[float], impulse: list[float]) -> dict:
    """Apply an impulse at a world point: dv = J/m, dw = I^-1 (r x J)."""
    body = STATE["world"].bodies[index]
    if body.static:
        return {"ok": False}
    j = np.asarray(impulse, dtype=float)
    r = np.asarray(point, dtype=float) - body.position
    body.velocity = body.velocity + j * body.inv_mass
    body.angular_velocity = body.angular_velocity + body.inv_inertia_world() @ np.cross(r, j)
    return {"ok": True}


def throw(origin: list[float], velocity: list[float], radius: float = 0.25, mass: float = 4.0,
          polyhedron: bool = False) -> dict:
    world = STATE["world"]
    if polyhedron:  # a random convex shape, tumbling, for the GJK scene
        STATE["thrown"] = STATE.get("thrown", 0) + 1
        shape = THROWABLE[STATE["thrown"] % len(THROWABLE)]()
        spin = np.random.default_rng(STATE["thrown"]).normal(scale=3.0, size=3)
        ball = world.add(Body(shape, 1.5, position=origin, velocity=velocity, angular_velocity=spin,
                              friction=0.6, name="thrown"))
    else:
        ball = world.add(Body(Sphere(radius), mass, position=origin, velocity=velocity, friction=0.5,
                              restitution=0.2, name="thrown"))
    return {"body": _describe(ball), "index": world.bodies.index(ball)}


ENDPOINTS = {"load": load, "advance": advance, "settings": settings, "fling": fling, "throw": throw}


def dispatch(name: str, args: str) -> str:
    return json.dumps(ENDPOINTS[name](**json.loads(args)))

"""The proof the slide asks for: energy drift, stable stacking, and a Newton's cradle that conserves momentum.

Writes results/metrics.json and the figures in results/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rigid.body import Body, Box  # noqa: E402
from rigid.integrators import SpringMass, energy_drift  # noqa: E402
from rigid.body import Sphere  # noqa: E402
from rigid.collision import box_box_axes, box_sphere  # noqa: E402
from rigid.gjk import distance, penetration  # noqa: E402
from rigid.scenes import cradle, polyhedra, pyramid, spinning_box, tower  # noqa: E402

RESULTS = ROOT / "results"
INK, SOFT = "#1d1d1f", "#8a8a8f"
COLORS = {"explicit": "#c2410c", "symplectic": "#2563eb", "verlet": "#15803d",
          "backward": "#c2410c", "midpoint": "#2563eb"}


def run(world, seconds, each=None):
    for _ in range(round(seconds / world.dt)):
        world.step()
        if each:
            each(world)


def integrators() -> dict:
    system = SpringMass(mass=1.0, stiffness=4.0)
    drift = energy_drift(system, 1.0, 0.0, dt=0.05, periods=100)
    return {"system": system, "drift": drift}


def gyroscope() -> dict:
    """Tumbling about the unstable middle axis, with each way of stepping w x (I w)."""
    out = {}
    for method in Body.GYRO_METHODS:
        w = spinning_box(axis=1, rate=5.0, wobble=0.05)
        body = w.bodies[0]
        body.gyro = method
        e0 = body.kinetic_energy()
        t, spin, energy = [], [], []

        def record(world, body=body):
            t.append(world.time)
            spin.append(body.angular_velocity_body())
            energy.append(body.kinetic_energy() / e0)

        run(w, 20, record)
        out[method] = {"t": np.array(t), "spin": np.array(spin), "energy": np.array(energy)}
    return out


def stacking() -> dict:
    """Residual motion of a settled tower against solver iterations, warm started or not."""
    heights = (4, 8, 12)
    iterations = (4, 8, 12, 20, 30, 50)
    out = {}
    for warm in (True, False):
        for h in heights:
            speeds = []
            for it in iterations:
                w = tower(h, iterations=it)
                w.warm_start = warm
                run(w, 3)
                tail = []
                run(w, 1, lambda world: tail.append(max(np.linalg.norm(b.velocity) for b in world.bodies)))
                speeds.append(float(np.median(tail)))
            out[(warm, h)] = speeds
    return {"heights": heights, "iterations": iterations, "speed": out}


def cradle_run() -> dict:
    w = cradle(balls=5, lifted=1)
    balls = [b for b in w.bodies if b.name == "ball"]
    t, vx, momentum, energy = [], [], [], []
    g = -w.gravity[1]

    def record(world):
        t.append(world.time)
        vx.append([b.velocity[0] for b in balls])
        momentum.append(sum(b.mass * b.velocity[0] for b in balls))
        energy.append(sum(0.5 * b.mass * b.velocity @ b.velocity + b.mass * g * b.position[1] for b in balls))

    run(w, 4, record)
    vx = np.array(vx)
    energy = np.array(energy)
    touch = int(np.argmax(np.abs(vx[:, 1]) > 0.1))  # the moment ball 1 hands over to ball 2
    arrive = int(np.argmax(np.abs(vx[:, -1]) > 0.1))  # ...and when it reaches the last ball
    before, after = vx[touch - 1, 0], vx[arrive + 5]
    return {"t": np.array(t), "vx": vx, "momentum": np.array(momentum), "energy": energy,
            "transfer": float(after[-1] / before), "left_behind": float(np.abs(after[:-1]).max() / before),
            "energy_kept": float(energy[-1] / energy[0])}


def pyramid_run() -> dict:
    w = pyramid(5)
    start = [b.position.copy() for b in w.bodies]
    tick = time.perf_counter()
    run(w, 10)
    elapsed = time.perf_counter() - tick
    steps = round(10 / w.dt)
    drift = max(float(np.linalg.norm(b.position - p)) for b, p in zip(w.bodies, start))
    return {"boxes": len(w.bodies) - 1, "drift_m": drift, "ms_per_step": 1000 * elapsed / steps,
            "contacts": len(w.contacts)}


def gjk_check(trials: int = 2000) -> dict:
    """GJK and EPA against closed forms: SAT depth for overlapping boxes, the box-sphere routine for gaps."""
    rng = np.random.default_rng(11)

    def orientation():
        q = rng.normal(size=4)
        return q / np.linalg.norm(q)

    depth_err, dist_err, overlaps, gaps = 0.0, 0.0, 0, 0
    for _ in range(trials):
        a = Body(Box(half=tuple(rng.uniform(0.2, 1.0, 3))), 1.0, orientation=orientation())
        b = Body(Box(half=tuple(rng.uniform(0.2, 1.0, 3))), 1.0, position=rng.normal(scale=0.7, size=3),
                 orientation=orientation())
        sat = min(o for _, o, _, _ in box_box_axes(a, b))
        if sat > 1e-3:
            overlaps += 1
            depth_err = max(depth_err, abs(penetration(a, b)[0] - sat))
        ball = Body(Sphere(0.3), 1.0, position=rng.normal(scale=1.5, size=3))
        r = a.rotation()
        local = r.T @ (ball.position - a.position)
        outside = np.linalg.norm(local - np.clip(local, -np.asarray(a.shape.half), a.shape.half))
        if outside > 0.3 + 1e-3:
            gaps += 1
            dist_err = max(dist_err, abs(distance(a, ball)[0] - (outside - 0.3)))
    return {"overlapping_box_pairs": overlaps, "max_depth_error_vs_sat": depth_err,
            "separated_box_sphere_pairs": gaps, "max_distance_error": dist_err}


def heap_run() -> dict:
    w = polyhedra()
    run(w, 8)
    moving = w.bodies[1:]
    return {"shapes": len(moving), "fastest_after_8s": max(float(np.linalg.norm(b.velocity)) for b in moving),
            "lowest_centre": min(float(b.position[1]) for b in moving)}


def plot(ints, gyro, stack, crad) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    fig, ax = plt.subplots(figsize=(10, 3.6))
    period = 2 * np.pi / ints["system"].omega
    for name, label in (("explicit", "Explicit Euler"), ("symplectic", "Semi-implicit Euler"),
                        ("verlet", "Velocity Verlet")):
        d = ints["drift"][name]
        ax.plot(d["t"] / period, np.abs(d["relative"]) + 1e-12, color=COLORS[name], lw=1, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("periods")
    ax.set_ylabel("|E - E0| / E0")
    ax.set_title("Spring-mass energy error, dt = T/31: explicit Euler grows without bound, the symplectic ones stay bounded",
                 fontsize=10)
    ax.legend(frameon=False, loc="center right")
    fig.tight_layout()
    fig.savefig(RESULTS / "energy_drift.png", dpi=150)
    plt.close(fig)

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True)
    mid = gyro["midpoint"]
    for k, (name, color, ls) in enumerate((("x (largest I)", "#9ca3af", "-"), ("y (middle I)", INK, "-"),
                                           ("z (smallest I)", "#9ca3af", "--"))):
        top.plot(mid["t"], mid["spin"][:, k], color=color, ls=ls, lw=1.4 if k == 1 else 0.9, label=name)
    top.set_ylabel("spin in body frame (rad/s)")
    top.set_title("Spun about its middle axis, the box keeps turning over (the tennis-racket theorem)", fontsize=10)
    top.legend(frameon=False, ncol=3, loc="lower right")
    for name, label in (("explicit", "explicit"), ("backward", "backward Euler"), ("midpoint", "implicit midpoint")):
        bottom.plot(gyro[name]["t"], gyro[name]["energy"], color=COLORS.get(name, "#c2410c"), lw=1.2,
                    ls="--" if name == "explicit" else "-", label=label)
    bottom.set_ylabel("kinetic energy / start")
    bottom.set_xlabel("seconds")
    bottom.set_ylim(0.6, 1.6)
    bottom.set_title("Stepping the gyroscopic term w x (I w): only the midpoint rule keeps the energy", fontsize=10)
    bottom.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(RESULTS / "gyroscope.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.8))
    shades = {4: "#93c5fd", 8: "#2563eb", 12: "#1e3a8a"}
    for (warm, h), speeds in stack["speed"].items():
        ax.plot(stack["iterations"], np.maximum(speeds, 1e-6), marker="o", ms=3, color=shades[h],
                ls="-" if warm else ":", label=f"{h} boxes, {'warm started' if warm else 'cold'}")
    ax.set_yscale("log")
    ax.set_xlabel("Gauss-Seidel iterations per step")
    ax.set_ylabel("median speed of fastest box (m/s)")
    ax.set_title("A settled tower should not move. Taller towers need more iterations; warm starting buys the most",
                 fontsize=10)
    ax.legend(frameon=False, ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "stacking.png", dpi=150)
    plt.close(fig)

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    for k in range(crad["vx"].shape[1]):
        top.plot(crad["t"], crad["vx"][:, k], lw=1.2, label=f"ball {k + 1}")
    top.set_ylabel("horizontal velocity (m/s)")
    top.set_title("Newton's cradle: the momentum passes down the line and back", fontsize=10)
    top.legend(frameon=False, ncol=5, fontsize=8)
    bottom.plot(crad["t"], crad["energy"] / crad["energy"][0], color=INK, lw=1.2, label="energy / start")
    bottom.set_ylabel("energy / start")
    bottom.set_xlabel("seconds")
    bottom.set_ylim(0.97, 1.01)
    bottom.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "cradle.png", dpi=150)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    ints = integrators()
    gyro = gyroscope()
    stack = stacking()
    crad = cradle_run()
    pyr = pyramid_run()
    metrics = {
        "gjk_epa": gjk_check(),
        "polyhedra_heap": heap_run(),
        "spring_energy_after_100_periods": {k: v["final_relative"] for k, v in ints["drift"].items()},
        "spring_energy_max_error": {k: v["max_relative"] for k, v in ints["drift"].items()},
        "gyro_energy_after_20s": {k: float(v["energy"][-1]) for k, v in gyro.items()},
        "middle_axis_flips_in_20s": int(np.sum(np.diff(np.sign(gyro["midpoint"]["spin"][:, 1])) != 0)),
        "stacking_median_speed": {f"{h} boxes, {'warm' if warm else 'cold'}": dict(zip(stack["iterations"], s))
                                  for (warm, h), s in stack["speed"].items()},
        "cradle": {k: crad[k] for k in ("transfer", "left_behind", "energy_kept")},
        "cradle_momentum_change_max": float(np.abs(np.diff(crad["momentum"])).max()),
        "pyramid": pyr,
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot(ints, gyro, stack, crad)
    print(json.dumps({k: metrics[k] for k in ("spring_energy_after_100_periods", "gyro_energy_after_20s",
                                              "middle_axis_flips_in_20s", "cradle", "pyramid",
                                              "gjk_epa", "polyhedra_heap")}, indent=2))


if __name__ == "__main__":
    main()

import numpy as np
import pytest

from rigid.scenes import SCENES, bridge, dominoes, pyramid


def run(world, seconds):
    for _ in range(round(seconds / world.dt)):
        world.step()


def test_five_level_pyramid_holds_for_ten_seconds():
    w = pyramid(5)
    start = [b.position.copy() for b in w.bodies]
    run(w, 10)
    drift = max(np.linalg.norm(b.position - p) for b, p in zip(w.bodies, start))
    assert drift < 0.02
    assert max(np.linalg.norm(b.velocity) for b in w.bodies) < 0.01


def test_dominoes_all_fall():
    w = dominoes(10)
    run(w, 6)
    tilts = [abs(np.degrees(2 * np.arcsin(np.linalg.norm(b.orientation[1:])))) for b in w.bodies[1:]]
    assert min(tilts) > 30  # every one has toppled


def test_bridge_sags_but_holds_its_load():
    w = bridge()
    run(w, 4)
    planks = [b for b in w.bodies if b.name == "plank"]
    boxes = [b for b in w.bodies if b.name == "box"]
    lowest_plank = min(p.position[1] for p in planks)
    assert lowest_plank < 2.0  # it hangs well below the post tops (y = 3)
    assert all(b.position[1] > lowest_plank for b in boxes)  # the boxes ride on it, none fell through
    gaps = [np.linalg.norm(pa - pb) for j in w.joints for pa, pb in [j.anchors()]]
    assert max(gaps) < 0.02


@pytest.mark.parametrize("name", list(SCENES))
def test_every_scene_runs(name):
    w = SCENES[name]()
    run(w, 0.5)
    assert all(np.all(np.isfinite(b.position)) for b in w.bodies)

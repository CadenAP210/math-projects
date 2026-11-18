import json

import pytest

from rigid.scenes import SCENES
from web.bridge import dispatch


def call(name, **args):
    return json.loads(dispatch(name, json.dumps(args)))


@pytest.mark.parametrize("scene", list(SCENES))
def test_each_scene_loads_and_advances(scene):
    loaded = call("load", scene=scene)
    n = len(loaded["bodies"])
    assert len(loaded["frame"]) == 7 * n
    out = call("advance", frames=3, steps_per_frame=2)
    assert len(out["frames"]) == 3 and all(len(f) == 7 * n for f in out["frames"])
    assert out["stats"]["time"] == pytest.approx(6 * loaded["dt"])


def test_a_fling_changes_momentum_by_the_impulse():
    call("load", scene="spin")
    call("fling", index=0, point=[0, 2, 0], impulse=[1.0, 0, 0])  # through the centre: no spin added
    stats = call("advance", frames=1, steps_per_frame=1)["stats"]
    assert stats["momentum"][0] == pytest.approx(1.0)


def test_a_thrown_ball_joins_the_frames():
    loaded = call("load", scene="pyramid", options={"levels": 2})
    thrown = call("throw", origin=[-4, 2, 0], velocity=[5, 0, 0])
    assert thrown["index"] == len(loaded["bodies"])
    frame = call("advance", frames=1, steps_per_frame=1)["frames"][0]
    assert len(frame) == 7 * (len(loaded["bodies"]) + 1)


def test_settings_reach_the_world():
    call("load", scene="tower")
    assert call("settings", iterations=3, warm_start=False) == {"iterations": 3, "warm_start": False}


def test_a_thrown_polyhedron_is_described_by_its_faces():
    call("load", scene="polyhedra", options={"count": 2})
    thrown = call("throw", origin=[-3, 2, 0], velocity=[4, 0, 0], polyhedron=True)
    body = thrown["body"]
    assert body["kind"] == "convex" and len(body["faces"]) >= 4
    assert all(0 <= i < len(body["vertices"]) for face in body["faces"] for i in face)

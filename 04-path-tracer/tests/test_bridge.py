import base64
import json

import pytest

from web.bridge import BUILDERS, ESTIMATORS, dispatch


def call(fn, **args):
    return json.loads(dispatch(fn, json.dumps(args)))


@pytest.mark.parametrize("scene", list(BUILDERS))
def test_every_scene_renders_passes(scene):
    info = call("load", scene=scene, size=16)
    assert info["size"] == 16
    out = call("sample", passes=2)
    assert out["samples"] == 2
    assert len(base64.b64decode(out["image"])) == 16 * 16 * 4
    assert out["variance_of_mean"] == pytest.approx(out["per_sample_variance"] / 2)


@pytest.mark.parametrize("estimator", list(ESTIMATORS))
def test_every_estimator_runs(estimator):
    call("load", scene="cornell", size=12, estimator=estimator)
    assert call("sample", passes=1)["samples"] == 1


def test_clicking_focuses_on_what_is_under_the_pointer_and_restarts():
    call("load", scene="focus", size=16)
    call("sample", passes=3)
    assert call("load", scene="focus", size=16)["focus_distance"] == pytest.approx(1.0)  # the glass sphere
    far = call("focus", x=0.5, y=0.5)  # the back wall, at z = 0.559 seen from z = -0.8
    assert far["changed"] and far["focus_distance"] == pytest.approx(1.359)
    assert call("sample", passes=1)["samples"] == 1


def test_furnace_page_reads_one():
    call("load", scene="furnace", size=16, roulette=False)
    out = call("sample", passes=1)
    assert out["mean"] == pytest.approx([1, 1, 1], abs=1e-9)

import base64
import json

import numpy as np

from tests.helpers import photo_of_page
from web import bridge

CORNERS = [[150, 60], [470, 90], [500, 420], [120, 400]]


def call(fn, **kw):
    return json.loads(bridge.dispatch(fn, json.dumps(kw)))


def _rgba(gray):
    g = np.clip(gray, 0, 255).astype(np.uint8)
    rgba = np.stack([g, g, g, np.full_like(g, 255)], -1)
    return {"width": g.shape[1], "height": g.shape[0], "data": base64.b64encode(rgba.tobytes()).decode()}


def _img(d):
    a = np.frombuffer(base64.b64decode(d["data"]), np.uint8)
    return a.reshape(d["height"], d["width"], -1) if d["channels"] == 3 else a.reshape(d["height"], d["width"])


def test_round_trip_scan_and_pdf():
    assert call("warm")["ok"]
    photo = photo_of_page(CORNERS, seed=4)
    res = call("load", image=_rgba(photo))
    assert res["found"]
    assert np.abs(np.array(res["corners"]) - CORNERS).max() < 1.0
    assert len(res["sides"]) == 4
    sc = call("scan", corners=res["corners"], mode="bw")
    page = _img(sc["image"])
    assert page.shape == (sc["size"][1], sc["size"][0]) and set(np.unique(page)) <= {0, 255}
    for mode in ("gray", "color", "raw"):
        assert _img(call("reclean", mode=mode)["image"]).shape[:2] == page.shape
    for method in ("mean", "gaussian", "sauvola", "otsu"):
        assert 0 < call("threshold", method=method, block=21, param=10 if method != "sauvola" else 0.2)["ink"] < 0.5
    pr = call("probe", x=10.0, y=10.0)
    assert abs(sum(n["w"] for n in pr["neighbours"]) - 1) < 1e-3
    assert call("add_page", label="one")["pages"] == ["one"]
    out = call("make_pdf")
    assert base64.b64decode(out["pdf"]).startswith(b"%PDF")
    assert call("remove_page", index=0)["pages"] == []
    assert call("make_pdf")["error"]


def test_stages_and_dlt():
    call("load", image=_rgba(photo_of_page(CORNERS, seed=5)))
    st = call("stages")
    assert st["quad"] is not None and len(st["refine"]) == 4 and st["edge_count"] > 100
    assert _img(st["accumulator"]).shape[0] == 180
    info = call("dlt_info", corners=CORNERS, size=[420, 594])
    assert info["residual"] < 1e-6
    assert info["cond_raw"] > 1e3 * info["cond_norm"]
    s = info["solvers"]
    assert s["svd_norm"] < 1e-6 and s["normal_norm"] < 1e-6


def test_stitch_endpoint():
    from tests.test_stitch import _scene
    from scanner import warp as W

    a = _scene(3)
    H = np.array([[1, 0, 60.0], [0, 1, 10.0], [0, 0, 1]])
    b = W.warp_perspective(a, np.linalg.inv(H), (400, 300))
    res = call("stitch", a=_rgba(a), b=_rgba(b))
    assert res["H"] is not None and np.allclose(np.array(res["H"])[:2, 2], [60, 10], atol=1.0)
    assert sum(res["inliers"]) > 20 and res["image"]["width"] > 400

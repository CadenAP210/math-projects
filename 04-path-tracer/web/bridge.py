"""JSON endpoints the web page calls through the shared Pyodide worker.

The page asks for one pass at a time (one sample per pixel), so the tab stays responsive and
the image sharpens visibly. Each reply carries the tonemapped image and the running numbers.
"""

from __future__ import annotations

import base64
import json

import numpy as np

from tracer.image import to_bytes
from tracer.render import Accumulator, Options, trace
from tracer.scenes import cornell, depth_of_field, furnace

ESTIMATORS = {
    "uniform": Options(sampling="uniform", nee=False, mis=False),
    "cosine": Options(sampling="cosine", nee=False, mis=False),
    "light": Options(sampling="cosine", nee=True, mis=False),
    "mis": Options(sampling="cosine", nee=True, mis=True),
}

BUILDERS = {
    "cornell": lambda: cornell("classic"),
    "panel": lambda: cornell("panel"),
    "glass": lambda: cornell("glass"),
    "focus": lambda: depth_of_field(focus="near"),
    "furnace": lambda: furnace("diffuse"),
}

STATE: dict = {}


def load(scene: str = "cornell", size: int = 96, estimator: str = "mis", roulette: bool = True,
         aperture: float | None = None) -> dict:
    if STATE.get("scene_name") != scene:
        STATE["scene"], STATE["camera"] = BUILDERS[scene]()
        STATE["scene_name"] = scene
    opts = ESTIMATORS[estimator]
    STATE["options"] = Options(sampling=opts.sampling, nee=opts.nee, mis=opts.mis, roulette=roulette)
    if aperture is not None and STATE["camera"].aperture > 0:
        STATE["camera"].aperture = aperture
    STATE["size"] = int(size)
    STATE["acc"] = Accumulator(STATE["size"], STATE["size"])
    STATE["rng"] = np.random.default_rng()
    return {"size": STATE["size"], "triangles": int(len(STATE["scene"].v0)),
            "spheres": int(len(STATE["scene"].sphere_radius)), "backend": STATE["scene"].backend,
            "focus_distance": _focus(), "aperture": STATE["camera"].aperture}


def _focus():
    cam = STATE["camera"]
    return round(float(cam.focus_distance or cam.frame()[4]), 4)


def sample(passes: int = 1) -> dict:
    acc, cam, rng = STATE["acc"], STATE["camera"], STATE["rng"]
    for _ in range(int(passes)):
        o, d = cam.rays(acc.width, acc.height, rng)
        acc.add(trace(STATE["scene"], o, d, rng, STATE["options"]))
    pixels = to_bytes(acc.mean())
    rgba = np.concatenate([pixels, np.full(pixels.shape[:2] + (1,), 255, np.uint8)], axis=2)
    per_sample = float(acc.variance().mean()) if acc.samples > 1 else None
    return {
        "samples": acc.samples,
        "image": base64.b64encode(rgba.tobytes()).decode(),
        "mean": [round(float(x), 5) for x in acc.mean().mean(axis=(0, 1))],
        # The variance of the image estimate falls as (per-sample variance) / N.
        "per_sample_variance": per_sample,
        "variance_of_mean": per_sample / acc.samples if per_sample is not None else None,
    }


def focus(x: float, y: float) -> dict:
    """Focus the thin lens on whatever is under the clicked point (x, y in 0..1 from the top left)."""
    cam = STATE["camera"]
    p, forward, right, up, _ = cam.frame()
    half_h = np.tan(np.radians(cam.vfov) / 2)
    d = forward + (2 * x - 1) * half_h * right + (1 - 2 * y) * half_h * up
    d = d / np.linalg.norm(d)
    hit = STATE["scene"].intersect(p[None, :], d[None, :])
    if not hit.found[0]:
        return {"focus_distance": _focus(), "changed": False}
    cam.focus_distance = float(hit.t[0] * (d @ forward))  # distance along the view axis, not the ray
    STATE["acc"] = Accumulator(STATE["size"], STATE["size"])
    return {"focus_distance": _focus(), "changed": True}


ENDPOINTS = {"load": load, "sample": sample, "focus": focus}


def dispatch(fn: str, args_json: str) -> str:
    return json.dumps(ENDPOINTS[fn](**json.loads(args_json)))

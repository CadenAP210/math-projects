import json

import pytest

from web import bridge

CALLS = [
    ("warm", {}),
    ("camera_start", {"image": "digit", "size": 64, "percent": 20}),
    ("camera_step", {"iters": 5}),
    ("compress_image", {"image": "shapes", "wavelet": "haar", "percent": 5, "size": 64}),
    ("basis", {"wavelet": "d4", "row": 3, "col": 11, "size": 64}),
    ("wavelet_shapes", {"wavelet": "d6"}),
    ("vector_trial", {"delta": 0.5, "rho": 0.2, "n": 60, "trials": 3}),
]


@pytest.mark.parametrize("fn,args", CALLS)
def test_every_endpoint_answers_through_dispatch(fn, args):
    out = json.loads(bridge.dispatch(fn, json.dumps(args)))
    assert isinstance(out, dict)


def test_camera_l1_improves_on_linear_for_the_digit():
    start = bridge.camera_start(image="digit", size=128, percent=25)
    step = bridge.camera_step(iters=300)
    assert step["psnr"] > start["linear_psnr"] + 1


def test_exact_reconstruction_reports_none():
    # Haar keeps the piecewise-constant picture exactly; the page shows that as "exact".
    assert bridge.compress_image(image="shapes", wavelet="haar", percent=10, size=256)["psnr"] is None


def test_wavelet_shapes_integrate_correctly():
    import numpy as np

    for w in ("haar", "d4", "d8"):
        r = bridge.wavelet_shapes(wavelet=w)
        phi, psi = np.array(r["phi"]), np.array(r["psi"])
        dt = r["support"] / (len(phi) - 1)
        assert phi.sum() * dt == pytest.approx(1, abs=1e-2)
        assert abs(psi.sum() * dt) < 1e-2

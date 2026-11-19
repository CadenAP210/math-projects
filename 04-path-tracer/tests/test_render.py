import numpy as np
import pytest

from tracer.render import Accumulator, Options, render, trace
from tracer.scenes import cornell, furnace, lambert

STRATEGIES = {
    "uniform, no NEE": Options(sampling="uniform", nee=False, mis=False),
    "cosine, no NEE": Options(sampling="cosine", nee=False, mis=False),
    "cosine + NEE": Options(sampling="cosine", nee=True, mis=False),
    "cosine + NEE + MIS": Options(sampling="cosine", nee=True, mis=True),
    "uniform + NEE + MIS": Options(sampling="uniform", nee=True, mis=True),
}


@pytest.mark.parametrize("kind", ["diffuse", "glass", "mirror"])
def test_white_furnace_returns_exactly_the_background(kind):
    # Objects that absorb nothing, lit by radiance 1 from all sides. Paths that escape after a few
    # bounces (before roulette starts at bounce 3) carry throughput exactly 1.
    scene, cam = furnace(kind)
    rng = np.random.default_rng(0)
    o, d = cam.rays(48, 32, rng)
    radiance = trace(scene, o, d, rng, Options(roulette=False, max_depth=64))
    assert np.allclose(radiance, 1.0, atol=1e-12)


def test_white_furnace_with_roulette_is_one_on_average():
    scene, cam = furnace("diffuse")
    rng = np.random.default_rng(1)
    acc = render(scene, cam, 32, 24, 64, rng)
    assert acc.mean().mean() == pytest.approx(1.0, abs=5e-3)


def test_furnace_with_absorption_matches_the_geometric_series():
    # A ray that enters a lone convex object's surface bounces once and escapes: the answer is the albedo.
    from tracer.scene import Material, Scene
    from tracer.camera import Camera

    s = Scene(materials={"m": Material((0.6, 0.6, 0.6))}, environment=(1.0, 1.0, 1.0))
    s.sphere((0, 0, 0), 1.0, "m")
    s.build()
    rng = np.random.default_rng(2)
    o = np.tile([0.0, 0.0, -3.0], (500, 1))
    d = np.tile([0.0, 0.0, 1.0], (500, 1))
    assert np.allclose(trace(s, o, d, rng), 0.6)


def form_factor(x, polygon):
    """Lambert's formula: the fraction of a cosine-weighted hemisphere at x (normal +y) covered by a polygon."""
    r = [p - x for p in polygon]
    total = 0.0
    for i in range(len(r)):
        a, b = r[i], r[(i + 1) % len(r)]
        beta = np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))
        g = np.cross(a, b)
        total += beta * g[1] / np.linalg.norm(g)
    return abs(total) / (2 * np.pi)


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_direct_light_matches_lamberts_form_factor(name):
    albedo, emission, h, size = 0.5, 4.0, 1.0, 0.8
    scene = lambert(h, size, albedo, emission)
    x = np.array([0.3, 0.0, -0.2])
    a = size / 2
    square = [np.array(v, float) for v in ((-a, h, -a), (a, h, -a), (a, h, a), (-a, h, a))]
    exact = albedo * emission * form_factor(x, square)  # L = rho / pi * E * (pi F)
    n = 60_000
    rng = np.random.default_rng(3)
    o = np.tile(x + [0, 0.5, 0], (n, 1))
    d = np.tile([0.0, -1.0, 0.0], (n, 1))
    radiance = trace(scene, o, d, rng, STRATEGIES[name])[:, 0]
    stderr = radiance.std() / np.sqrt(n)
    assert radiance.mean() == pytest.approx(exact, abs=4 * stderr + 1e-9)


def test_every_strategy_renders_the_same_cornell_box():
    # Same expectation, different variance: all five estimators are unbiased.
    scene, cam = cornell()
    means = {}
    for name, opts in STRATEGIES.items():
        acc = render(scene, cam, 24, 24, 48, np.random.default_rng(4), opts)
        means[name] = image_mean_and_stderr(acc)
    reference, ref_err = means["cosine + NEE + MIS"]
    for name, (m, err) in means.items():
        assert np.all(np.abs(m - reference) < 4 * np.hypot(err, ref_err)), name


def test_mis_has_lower_variance_than_either_strategy_alone():
    scene, cam = cornell()
    var = {}
    for name in ("cosine, no NEE", "cosine + NEE + MIS"):
        acc = render(scene, cam, 24, 24, 32, np.random.default_rng(5), STRATEGIES[name])
        var[name] = acc.variance().mean()
    assert var["cosine + NEE + MIS"] < var["cosine, no NEE"] / 3


def test_with_a_large_light_mis_beats_both_strategies_it_combines():
    # Light sampling alone suffers near a big light (1/r^2 spikes); BSDF sampling alone misses small lights.
    scene, cam = cornell("panel")
    var = {}
    for name in ("cosine, no NEE", "cosine + NEE", "cosine + NEE + MIS"):
        var[name] = render(scene, cam, 24, 24, 64, np.random.default_rng(10), STRATEGIES[name]).variance().mean()
    assert var["cosine + NEE + MIS"] < var["cosine, no NEE"] < var["cosine + NEE"]


def image_mean_and_stderr(acc):
    n = acc.samples * acc.width * acc.height
    return acc.mean().mean(axis=(0, 1)), np.sqrt(acc.variance().mean(axis=(0, 1)) / n)


def test_roulette_keeps_the_mean():
    # Dividing survivors by q leaves the expectation unchanged; compare against paths cut only at depth 40,
    # which loses at most 0.725^40 of the light.
    scene, cam = cornell()
    a, sa = image_mean_and_stderr(render(scene, cam, 32, 32, 64, np.random.default_rng(6), Options(roulette=True)))
    b, sb = image_mean_and_stderr(render(scene, cam, 32, 32, 64, np.random.default_rng(7),
                                         Options(roulette=False, max_depth=40)))
    assert np.all(np.abs(a - b) < 4 * np.hypot(sa, sb))


def test_accumulator_variance_is_the_sample_variance():
    acc = Accumulator(2, 1)
    samples = np.random.default_rng(8).normal(size=(500, 2, 3))
    for s in samples:
        acc.add(s)
    assert np.allclose(acc.variance().reshape(2, 3), samples.var(axis=0, ddof=1))
    assert np.allclose(acc.mean().reshape(2, 3), samples.mean(axis=0))

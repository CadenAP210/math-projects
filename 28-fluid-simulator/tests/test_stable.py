import numpy as np
import pytest

from flow import stable as S


@pytest.mark.parametrize("box", [False, True])
def test_projection_is_divergence_free_and_idempotent(box):
    rng = np.random.default_rng(0)
    g = S.Grid(32, box)
    u, v = rng.normal(size=(2, 32, 32))
    a, b = g.project(u, v)
    assert np.abs(g.divergence(a, b)).max() < 1e-11
    a2, b2 = g.project(a, b)
    assert max(np.abs(a2 - a).max(), np.abs(b2 - b).max()) < 1e-13
    assert g.energy(a, b) < g.energy(u, v)


def test_projection_removes_a_gradient_orthogonally():
    rng = np.random.default_rng(1)
    g = S.Grid(32)
    u, v = rng.normal(size=(2, 32, 32))
    a, b = g.project(u, v)
    ru, rv = u - a, v - b
    assert abs(np.mean(a * ru + b * rv)) < 1e-13
    # the removed part has no curl
    assert np.abs(g.vorticity(ru, rv)).max() < 1e-10


def test_projection_leaves_a_divergence_free_field_alone():
    g = S.Grid(32, box=True)
    u = np.sin(2 * np.pi * g.X) * np.cos(2 * np.pi * g.Y)
    v = -np.cos(2 * np.pi * g.X) * np.sin(2 * np.pi * g.Y)
    a, b = g.project(u, v)
    assert max(np.abs(a - u).max(), np.abs(b - v).max()) < 1e-12


def test_box_keeps_mirror_symmetry():
    """The doubled field the box projects on is odd in u across x walls, so the projected field is too."""
    rng = np.random.default_rng(2)
    g = S.Grid(16, box=True)
    u, v = g.project(*rng.normal(size=(2, 16, 16)))
    U, V = g.spectra(u, v)
    ext = np.fft.ifft2(U).real
    assert np.abs(ext + ext[:, ::-1]).max() < 1e-12  # odd about x = 0 (and x = 1)


def test_diffusion_is_exact_for_a_fourier_mode():
    g = S.Grid(32)
    u = np.sin(2 * np.pi * 3 * g.X)
    v = np.zeros_like(u)
    nu, dt = 0.01, 0.3
    a, _ = g.diffuse(u, v, nu, dt)
    assert np.abs(a - u * np.exp(-nu * (6 * np.pi) ** 2 * dt)).max() < 1e-13


def test_uniform_flow_is_carried_exactly_by_whole_cells():
    g = S.Grid(16)
    q = np.random.default_rng(3).random((16, 16))
    u = np.ones((16, 16))
    v = np.zeros((16, 16))
    out = g.advect([q], u, v, dt=2 * g.h)[0]  # two whole cells: no interpolation
    assert np.abs(out - np.roll(q, 2, axis=1)).max() < 1e-12


def test_unlimited_maccormack_is_second_order_and_linear_first():
    errs = {"linear": [], "maccormack_unlimited": []}
    for n in (16, 32, 64):
        g = S.Grid(n)
        u, v = np.ones((n, n)), 0.5 * np.ones((n, n))
        dt = 0.37 / n
        steps = int(round(0.5 / dt))
        for s in errs:
            q = np.sin(2 * np.pi * g.X) * np.cos(2 * np.pi * g.Y)
            for _ in range(steps):
                q = g.advect([q], u, v, dt, s)[0]
            t = steps * dt
            exact = np.sin(2 * np.pi * (g.X - t)) * np.cos(2 * np.pi * (g.Y - 0.5 * t))
            errs[s].append(np.abs(q - exact).max())
    lin = np.log2(errs["linear"][1] / errs["linear"][2])
    mac = np.log2(errs["maccormack_unlimited"][1] / errs["maccormack_unlimited"][2])
    assert 0.7 < lin < 1.3
    assert 1.8 < mac < 2.2


def test_limited_maccormack_never_overshoots():
    g = S.Grid(32)
    q = (np.abs(g.X - 0.5) < 0.2).astype(float)  # a step: the hardest case for overshoot
    u, v = np.ones((32, 32)), 0.3 * np.ones((32, 32))
    for _ in range(40):
        q = g.advect([q], u, v, 0.013, "maccormack")[0]
    assert q.min() >= -1e-12 and q.max() <= 1 + 1e-12


def test_stable_at_large_time_steps():
    rng = np.random.default_rng(4)
    f = S.Fluid(32, box=True, dyes=1)
    f.u, f.v = f.grid.project(*rng.normal(size=(2, 32, 32)))
    dt = 10 * f.grid.h / np.max(np.hypot(f.u, f.v))
    e = [f.grid.energy(f.u, f.v)]
    for _ in range(20):
        f.step(dt)
        e.append(f.grid.energy(f.u, f.v))
    assert np.isfinite(e).all() and np.all(np.diff(e) <= 1e-12)


def test_taylor_green_with_viscosity_decays_at_the_right_rate():
    f = S.taylor_green(32, nu=0.02, scheme="maccormack_unlimited")
    e0 = f.grid.energy(f.u, f.v)
    dt = 0.002
    for _ in range(50):
        f.step(dt)
    rate = -np.log(f.grid.energy(f.u, f.v) / e0) / (50 * dt)
    nu_eff = rate / (16 * np.pi**2)
    assert 0.02 < nu_eff < 0.0215  # the physical value plus a little numerical viscosity


def test_splat_adds_dye_and_momentum():
    f = S.Fluid(32, box=True, dyes=2)
    f.splat(0.5, 0.5, 1.0, 0.0, dye=1)
    assert f.dye[1].max() > 0.5 and f.dye[0].max() == 0
    f.step(0.01)
    assert np.abs(f.grid.divergence(f.u, f.v)).max() < 1e-11
    assert f.u.max() > 0.1


def test_vorticity_confinement_keeps_the_field_finite_and_projected():
    f = S.Fluid(32, box=True, dyes=0, confinement=5.0)
    f.splat(0.4, 0.5, 0, 1)
    f.splat(0.6, 0.5, 0, -1)
    for _ in range(10):
        f.step(0.01)
    assert np.isfinite(f.u).all() and np.abs(f.grid.divergence(f.u, f.v)).max() < 1e-11

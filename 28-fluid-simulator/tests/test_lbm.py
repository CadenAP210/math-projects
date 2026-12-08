import numpy as np
import pytest

from flow import analysis as an
from flow import lbm


def test_lattice_weights_and_symmetry():
    assert abs(lbm.W.sum() - 1) < 1e-15
    assert np.all(lbm.C[lbm.OPP] == -lbm.C)
    # second moment is isotropic with cs² = 1/3
    assert np.allclose(np.einsum("i,ia,ib->ab", lbm.W, lbm.C, lbm.C), np.eye(2) / 3)


def test_equilibrium_moments():
    rng = np.random.default_rng(0)
    rho = 1 + 0.1 * rng.random((4, 5))
    ux, uy = 0.05 * rng.normal(size=(2, 4, 5))
    f = lbm.equilibrium(rho, ux, uy)
    assert np.allclose(f.sum(0), rho, atol=1e-15)
    assert np.allclose(np.tensordot(lbm.CX, f, 1), rho * ux, atol=1e-15)
    assert np.allclose(np.tensordot(lbm.CY, f, 1), rho * uy, atol=1e-15)
    # momentum flux: ρ u u + p I with p = ρ cs²
    pxy = np.einsum("i,i,ixy->xy", lbm.CX, lbm.CY, f)
    assert np.allclose(pxy, rho * ux * uy, atol=1e-15)
    pxx = np.einsum("i,ixy->xy", lbm.CX**2, f)
    assert np.allclose(pxx, rho * ux * ux + rho / 3, atol=1e-15)


def test_mass_is_conserved_in_a_closed_box():
    lat = lbm.cavity(16, 0.8, 0.05)
    m0 = lat.f[:, ~lat.solid].sum()
    lat.step(500)
    assert abs(lat.f[:, ~lat.solid].sum() / m0 - 1) < 1e-12


def test_momentum_is_conserved_on_a_torus():
    lat = lbm.taylor_green(16, 0.7, 0.03)
    p0 = np.tensordot(lbm.CX, lat.f, 1).sum()
    lat.step(200)
    assert abs(np.tensordot(lbm.CX, lat.f, 1).sum() - p0) < 1e-12


@pytest.mark.parametrize("tau", [0.6, 0.8, 1.3])
def test_poiseuille_is_a_parabola_with_the_predicted_slip(tau):
    r = an.poiseuille_sweep(ny=8, taus=(tau,))["rows"][0]
    assert r["shape_err"] < 1e-9
    assert abs(r["slip"] / r["slip_pred"] - 1) < 1e-6


def test_poiseuille_is_exact_at_the_magic_tau():
    r = an.poiseuille_sweep(ny=8, taus=(0.5 + np.sqrt(3 / 16),))["rows"][0]
    assert r["rel_err"] < 1e-10


def test_taylor_green_viscosity():
    rows = an.lbm_taylor_green(taus=(0.6, 1.0), sizes=(64,))["rows"]
    for r in rows:
        assert abs(r["rel"]) < 0.01


def test_cavity_lid_drives_the_flow_clockwise():
    lat = lbm.cavity(16, 0.8, 0.05)
    lat.step(600)
    ux, uy = lat.velocity()
    assert ux[-2, 1:-1].mean() > 0  # under the lid, flow follows it
    assert ux[1:-1, 8][2:6].mean() < 0  # return flow near the bottom


def test_obstacle_feels_drag_downstream():
    lat = lbm.cylinder_tunnel(96, 48, 10, 20, 0.05)
    lat.step(800)
    fx, fy = lat.obstacle_force()
    assert fx > 0 and abs(fy) < fx


def test_williamson_fit():
    assert abs(an.williamson_st(100) - 0.1643) < 1e-4

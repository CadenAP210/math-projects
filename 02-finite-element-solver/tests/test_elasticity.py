import numpy as np
import pytest
import sympy as sy

from fem import adaptive as A
from fem import elasticity as El
from fem import geometry as G
from fem import mesh as M

MAT = El.Material(E=1000.0, nu=0.3, thickness=1.0)


def test_rigid_motions_cost_no_energy():
    m = G.mesh_domain(G.l_shape(), 0.3)
    K, _ = El.assemble(m, MAT)
    x, y = m.nodes.T
    for ux, uy in [(np.ones_like(x), 0 * x), (0 * x, np.ones_like(x)), (-y, x)]:
        U = np.column_stack([ux, uy]).ravel()
        assert np.abs(K @ U).max() < 1e-9
    assert K.is_symmetric()
    w = np.linalg.eigvalsh(K.toarray())
    assert np.all(np.abs(w[:3]) < 1e-8) and w[3] > 1e-3  # exactly three zero modes


def test_patch_test_linear_displacement_is_exact():
    m = G.mesh_domain(G.unit_square(), 0.2)
    rng = np.random.default_rng(2)
    inner = np.setdiff1d(np.arange(m.n_nodes), m.boundary_nodes())
    m.nodes[inner] += rng.uniform(-0.02, 0.02, (len(inner), 2))
    fn = lambda x, y: (0.01 + 0.002 * x - 0.001 * y, -0.02 + 0.003 * x + 0.004 * y)
    K, F = El.assemble(m, MAT)
    s = El.solve(m, MAT, F, range(4), K=K, fixed_value=fn, tol=1e-14)
    ux, uy = fn(*m.nodes.T)
    assert np.abs(s.u - np.column_stack([ux, uy])).max() < 1e-10
    # Constant strain gives the same stress in every element.
    assert np.ptp(s.stress, axis=0).max() < 1e-9 * np.abs(s.stress).max()


def manufactured():
    """Body force for a chosen displacement, derived symbolically: b = −div σ(u)."""
    x, y = sy.symbols("x y")
    ux = sy.sin(sy.pi * x) * sy.sin(sy.pi * y)
    uy = x * y * (1 - x) * (1 - y)
    E, v = MAT.E, MAT.nu
    c = E / (1 - v**2)
    exx, eyy, gxy = sy.diff(ux, x), sy.diff(uy, y), sy.diff(ux, y) + sy.diff(uy, x)
    sxx, syy, sxy = c * (exx + v * eyy), c * (v * exx + eyy), c * (1 - v) / 2 * gxy
    bx = -(sy.diff(sxx, x) + sy.diff(sxy, y))
    by = -(sy.diff(sxy, x) + sy.diff(syy, y))
    f = lambda e: sy.lambdify((x, y), e, "numpy")
    exact = lambda X, Y: (f(ux)(X, Y), f(uy)(X, Y))
    grad = lambda X, Y: ((f(sy.diff(ux, x))(X, Y), f(sy.diff(ux, y))(X, Y)),
                         (f(sy.diff(uy, x))(X, Y), f(sy.diff(uy, y))(X, Y)))
    body = lambda X, Y: (f(bx)(X, Y), f(by)(X, Y))
    return exact, grad, body


def test_manufactured_elasticity_converges_at_the_predicted_rates():
    exact, grad, body = manufactured()
    m = G.mesh_domain(G.unit_square(), 0.25)
    hs, l2, h1 = [], [], []
    for _ in range(4):
        K, F = El.assemble(m, MAT, body)
        s = El.solve(m, MAT, F, range(4), K=K, tol=1e-12)
        e = El.errors(m, s.u, exact, grad)
        hs.append(m.h()), l2.append(e[0]), h1.append(e[1])
        m = M.refine_uniform(m)
    assert np.polyfit(np.log(hs[1:]), np.log(l2[1:]), 1)[0] == pytest.approx(2.0, abs=0.08)
    assert np.polyfit(np.log(hs[1:]), np.log(h1[1:]), 1)[0] == pytest.approx(1.0, abs=0.05)


def test_traction_adds_up_to_the_applied_force():
    b = G.bracket(8.0)
    m = G.mesh_domain(b.domain, 3.0)
    F = El.traction(m, b.load_tags, (2.0, -5.0), thickness=6.0)
    assert F[0::2].sum() == pytest.approx(2.0 * 24 * 6)
    assert F[1::2].sum() == pytest.approx(-5.0 * 24 * 6)


def test_cantilever_matches_timoshenko_beam_theory():
    L, D, P = 10.0, 1.0, 1.0
    I, Gs = D**3 / 12, MAT.E / (2 * (1 + MAT.nu))
    theory = P * L**3 / (3 * MAT.E * I) + P * L / (5 / 6 * Gs * D)
    m = M.refine_uniform(M.refine_uniform(G.mesh_domain(G.cantilever(L, D), 0.25)))
    s = El.solve(m, MAT, El.traction(m, [1], (0, -P / D)), [3])
    tip = -s.u[m.nodes[:, 0] > L - 1e-9, 1].mean()
    assert tip == pytest.approx(theory, rel=0.015)
    # Bending stress at the clamp is about M c / I = P L (D/2) / I, tension on top.
    c = m.nodes[m.elems].mean(1)
    top = (c[:, 0] > 2) & (c[:, 0] < 3) & (c[:, 1] > 0.4)
    expected = P * (L - c[top, 0]) * c[top, 1] / I
    assert np.allclose(s.stress[top, 0], expected, rtol=0.1)


def test_load_superposition():
    b = G.bracket(8.0)
    m = G.mesh_domain(b.domain, 4.0)
    mat = El.POLYCARBONATE
    K, _ = El.assemble(m, mat)
    sx = El.solve(m, mat, El.traction(m, b.load_tags, (1, 0), 6), b.hole_tags, K=K, tol=1e-12)
    sy_ = El.solve(m, mat, El.traction(m, b.load_tags, (0, 1), 6), b.hole_tags, K=K, tol=1e-12)
    both = El.solve(m, mat, El.traction(m, b.load_tags, (3, -2), 6), b.hole_tags, K=K, tol=1e-12)
    assert np.allclose(both.u, 3 * sx.u - 2 * sy_.u, atol=1e-8 * np.abs(both.u).max())


def graded_peak(fillet, rounds):
    mat = El.POLYCARBONATE
    b = G.bracket(fillet)
    m = M.label_longest_edge(G.mesh_domain(b.domain, 4.0))
    peaks = []
    for k in range(rounds + 1):
        s = El.solve(m, mat, El.traction(m, b.load_tags, (0, -20 / (24 * 6)), 6), b.hole_tags)
        near = np.hypot(m.nodes[:, 0] - 24 - fillet, m.nodes[:, 1] - 96 + fillet) < fillet + 6
        peaks.append(El.principal_difference(El.nodal(m, s.stress))[near].max())
        if k < rounds:
            m = M.bisect(m, A.dorfler(El.zz_estimate(m, s.stress), 0.3))
    return np.array(peaks)


def test_sharp_corner_stress_keeps_growing_but_a_fillet_converges():
    sharp = graded_peak(0.0, 12)
    round_ = graded_peak(8.0, 12)
    assert sharp[12] > 1.6 * sharp[8] > 1.6**2 * sharp[4] * 0.8
    assert abs(round_[12] - round_[8]) < 0.08 * round_[12]
    assert sharp[12] > 3 * round_[12]


def test_bigger_fillets_lower_the_peak_stress():
    peaks = [graded_peak(r, 8)[-1] for r in (4.0, 8.0, 16.0)]
    assert peaks[0] > peaks[1] > peaks[2]

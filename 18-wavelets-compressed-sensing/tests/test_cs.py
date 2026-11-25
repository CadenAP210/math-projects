import numpy as np
import pytest

from sparsity import camera, cs, experiments


def problem(n=128, m=60, k=8, seed=0):
    rng = np.random.default_rng(seed)
    A = cs.gaussian(m, n, rng)
    x = np.zeros(n)
    x[rng.choice(n, k, replace=False)] = rng.normal(size=k)
    return A, x, A @ x


def test_gaussian_columns_have_unit_norm():
    A = cs.gaussian(20, 50, np.random.default_rng(0))
    assert np.allclose(np.linalg.norm(A, axis=0), 1)


def test_soft_threshold_is_the_prox_of_l1():
    # prox(v) = argmin_x ½(x − v)² + t|x|; check against a brute-force grid.
    grid = np.linspace(-5, 5, 200001)
    for v in (-3.0, -0.4, 0.0, 0.7, 2.5):
        best = grid[np.argmin(0.5 * (grid - v) ** 2 + 1.0 * np.abs(grid))]
        assert cs.soft(np.array(v), 1.0) == pytest.approx(best, abs=1e-4)


def test_power_iteration_norm():
    A, _, _ = problem()
    true = np.linalg.norm(A, 2) ** 2
    # Power iteration approaches ‖A‖² from below; the 1% margin must keep the estimate above it (a safe step).
    assert true < cs.Dense(A).norm_squared() <= 1.01 * true


def test_fwht_matches_hadamard_matrix():
    H = np.array([[1.0]])
    for _ in range(5):
        H = np.block([[H, H], [H, -H]])
    x = np.random.default_rng(2).normal(size=32)
    assert np.allclose(cs.fwht(x), H @ x)


@pytest.mark.parametrize("strategy", camera.STRATEGIES)
def test_camera_operator_adjoint_and_column_norms(strategy):
    c = camera.SinglePixelCamera(16, 70, strategy, seed=3)
    A = np.array([c.matvec(e) for e in np.eye(256)]).T
    assert np.allclose(np.array([c.rmatvec(e) for e in np.eye(70)]), A)
    assert np.allclose(np.linalg.norm(A, axis=0), 1)
    assert np.linalg.norm(A, 2) ** 2 == pytest.approx(c.norm_squared())
    p = c.pattern(7)
    assert set(np.unique(p)) == {-1.0, 1.0}
    assert np.allclose(p.ravel() / 16 * np.sqrt(256 / 70), A[7])
    assert c.mask().sum() == 70


def test_all_patterns_recover_the_scene_linearly(images):
    img = images["digit64"]
    c = camera.SinglePixelCamera(64, 64 * 64, "lowpass")
    assert np.allclose(c.linear(c.matvec(img.ravel())), img)


def test_multilevel_takes_the_lowest_sequencies_first():
    c = camera.SinglePixelCamera(32, 200, "multilevel", seed=0, dense_share=0.5)
    s = camera.sequency(32)
    r = np.hypot(s[:, None], s[None, :]).ravel()
    lowest = np.argsort(r, kind="stable")[:100]
    assert set(lowest) <= set(c.idx)


def test_ista_and_fista_reach_the_same_minimum_and_fista_is_faster():
    A, _, y = problem()
    op = cs.Dense(A)
    lam = 0.05 * cs.lam_max(op, y)
    ref = cs.ista(op, y, lam, 20000, fast=True, record=True).objective[-1]
    slow = np.array(cs.ista(op, y, lam, 400, record=True).objective) - ref
    fast = np.array(cs.ista(op, y, lam, 400, fast=True, record=True).objective) - ref
    assert slow[-1] < 1e-3 and fast[-1] < 1e-10
    assert np.all(np.diff(slow) <= 1e-12)  # ISTA decreases F monotonically
    k = np.arange(1, 401)
    L = op.norm_squared()
    R2 = np.linalg.norm(cs.ista(op, y, lam, 20000, fast=True).x) ** 2  # x0 = 0
    assert np.all(slow <= L * R2 / (2 * k) + 1e-12)
    assert np.all(fast <= 2 * L * R2 / (k + 1) ** 2 + 1e-12)


def test_ista_fixed_point_satisfies_optimality():
    A, _, y = problem(seed=4)
    op = cs.Dense(A)
    lam = 0.1 * cs.lam_max(op, y)
    x = cs.ista(op, y, lam, 20000, fast=True).x
    g = A.T @ (A @ x - y)
    on = x != 0
    assert np.allclose(g[on], -lam * np.sign(x[on]), atol=1e-7)  # subgradient condition on the support
    assert np.all(np.abs(g[~on]) <= lam + 1e-7)  # and off it


def test_lam_max_gives_zero():
    A, _, y = problem(seed=5)
    op = cs.Dense(A)
    assert np.allclose(cs.ista(op, y, cs.lam_max(op, y), 50).x, 0)


def test_l1_recovers_sparse_vector_exactly_where_least_squares_fails():
    A, x, y = problem(n=200, m=80, k=15, seed=6)
    assert np.linalg.norm(cs.recover(A, y) - x) / np.linalg.norm(x) < 1e-8
    assert np.linalg.norm(cs.min_norm(A, y) - x) / np.linalg.norm(x) > 0.3


def test_l1_agrees_with_basis_pursuit_lp_from_project_15():
    A, x, y = problem(n=100, m=45, k=10, seed=7)
    xb, cert = cs.basis_pursuit_lp(A, y)
    assert cert.valid
    assert np.allclose(xb, x, atol=1e-7)
    assert np.allclose(cs.recover(A, y), xb, atol=1e-7)


def test_l1_fails_far_above_the_transition():
    A, x, y = problem(n=200, m=40, k=30, seed=8)
    assert np.linalg.norm(cs.recover(A, y) - x) / np.linalg.norm(x) > 0.1


def test_transition_curve_known_values():
    # Donoho and Tanner's weak threshold at δ = 1/2 is ρ ≈ 0.385; it rises to 1 as δ → 1.
    rho = cs.transition_curve(np.array([0.1, 0.5, 0.9, 0.999]))
    assert rho[1] == pytest.approx(0.385, abs=0.003)
    assert np.all(np.diff(rho) > 0)
    assert rho[-1] > 0.9


def test_batched_recovery_matches_single():
    rng = np.random.default_rng(9)
    A = np.stack([cs.gaussian(40, 100, rng) for _ in range(3)])
    x = experiments.sparse_vectors(3, 100, 6, rng)
    y = np.einsum("tmn,tn->tm", A, x)
    assert np.allclose(experiments.batched_recover(A, y), x, atol=1e-8)


def test_phase_transition_is_monotone_at_the_corners():
    rate = experiments.phase_transition(60, [0.3, 0.8], [0.1, 0.9], trials=6, seed=1)
    assert rate[0, 1] == 1.0  # few nonzeros, many measurements
    assert rate[1, 0] == 0.0  # many nonzeros, few measurements


def test_rip_constants_concentrate():
    s = experiments.rip_spread(200, 400, 10, draws=50)
    assert s[:, 0].min() > 0.4 and s[:, 1].max() < 1.8


def test_exactly_sparse_image_is_recovered_from_a_quarter_of_measurements():
    from sparsity import dwt, filters

    rng = np.random.default_rng(3)
    c = np.zeros((32, 32))
    c.flat[rng.choice(1024, 40, replace=False)] = rng.normal(size=40)
    img = dwt.waverec2(c, filters.get("d4"))
    r = experiments.recover_image(img, 0.25, "d4", "random", lam_ratio=1e-4, iters=3000)
    assert np.abs(r["coeffs"] - c).max() < 1e-2


def test_compressed_sensing_beats_its_linear_answer_on_a_sparse_image(images):
    from sparsity.compress import psnr

    img = images["digit64"]
    r = experiments.recover_image(img, 0.25, "d4", "multilevel")
    assert psnr(img, r["image"]) > psnr(img, r["linear"]) + 5


def test_noise_degrades_gracefully(images):
    from sparsity.compress import psnr

    img = images["digit64"]
    clean = psnr(img, experiments.recover_image(img, 0.25)["image"])
    noisy = psnr(img, experiments.recover_image(img, 0.25, noise=0.05, lam_ratio=1e-2)["image"])
    assert clean > noisy > clean - 10

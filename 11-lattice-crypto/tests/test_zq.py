import numpy as np
import pytest

from lattice.zq import DiscreteGaussian, centered, mat_inv_mod, solve_mod


def test_centered_range():
    x = np.arange(-20, 20)
    c = centered(x, 7)
    assert np.all((c > -7 / 2) & (c <= 7 / 2))
    assert np.all((c - x) % 7 == 0)


def test_matrix_inverse_mod_prime():
    rng = np.random.default_rng(0)
    q = 257
    A = rng.integers(0, q, (12, 12))
    Ai = mat_inv_mod(A, q)
    assert np.array_equal(A @ Ai % q, np.eye(12, dtype=np.int64))
    s = rng.integers(0, q, 12)
    assert np.array_equal(solve_mod(A, A @ s % q, q), s)


def test_singular_matrix_raises():
    A = np.array([[1, 2], [2, 4]])
    with pytest.raises(ValueError):
        mat_inv_mod(A, 7)


@pytest.mark.parametrize("sigma", [0.8, 3.0, 10.0])
def test_discrete_gaussian_moments(sigma):
    g = DiscreteGaussian(sigma)
    assert g.pmf.sum() == pytest.approx(1.0)
    assert np.allclose(g.pmf, g.pmf[::-1])
    x = g.sample(400_000, np.random.default_rng(1))
    assert abs(x.mean()) < 0.05 * sigma
    assert x.var() == pytest.approx(g.variance, rel=0.02)
    if sigma >= 3:
        # for σ well above the smoothing parameter the discrete variance is σ² to many digits
        assert g.variance == pytest.approx(sigma**2, rel=1e-6)

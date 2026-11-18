import numpy as np
import pytest

from tides.linalg import householder_qr, solve_least_squares

rng = np.random.default_rng(0)


def test_qr_factors_reconstruct_and_q_is_orthonormal():
    a = rng.normal(size=(40, 7))
    q, r = householder_qr(a)
    np.testing.assert_allclose(q @ r, a, atol=1e-12)
    np.testing.assert_allclose(q.T @ q, np.eye(7), atol=1e-12)
    np.testing.assert_allclose(r, np.triu(r))


def test_least_squares_matches_numpy():
    a = rng.normal(size=(200, 12))
    b = rng.normal(size=200)
    np.testing.assert_allclose(solve_least_squares(a, b), np.linalg.lstsq(a, b, rcond=None)[0], atol=1e-12)


def test_rank_deficient_system_is_rejected():
    a = rng.normal(size=(30, 4))
    a[:, 3] = a[:, 0] + a[:, 1]
    with pytest.raises(np.linalg.LinAlgError):
        solve_least_squares(a, rng.normal(size=30))

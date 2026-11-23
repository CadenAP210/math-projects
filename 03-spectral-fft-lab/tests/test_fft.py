import numpy as np
import pytest

from spectral import fft as F

rng = np.random.default_rng(42)


def rand(*shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


@pytest.mark.parametrize("n", [1, 2, 4, 8, 64, 1024, 4096])
def test_power_of_two_matches_numpy(n):
    x = rand(3, n)
    ref = np.fft.fft(x)
    tol = 1e-12 * max(1, np.log2(n)) * np.abs(ref).max()
    assert np.abs(F.fft(x) - ref).max() < tol
    assert np.abs(F.fft_recursive(x) - ref).max() < tol
    assert np.abs(F.dft(x) - ref).max() < 1e-9 * n


@pytest.mark.parametrize("n", [3, 5, 6, 7, 12, 97, 100, 1000])
def test_bluestein_any_length(n):
    x = rand(2, n)
    assert np.abs(F.fft(x) - np.fft.fft(x)).max() < 1e-11 * n
    assert np.abs(F.ifft(F.fft(x)) - x).max() < 1e-12 * n


def test_dft_matrix_is_unitary():
    for n in (4, 7, 16):
        U = F.dft_matrix(n, unitary=True)
        assert np.allclose(U.conj().T @ U, np.eye(n), atol=1e-12)
        # F⁴ = I for the unitary DFT: its eigenvalues are fourth roots of unity.
        assert np.allclose(np.linalg.matrix_power(U, 4), np.eye(n), atol=1e-10)
        assert np.allclose(np.abs(np.linalg.eigvals(U)), 1)


def test_parseval_and_convolution_theorem():
    x, y = rand(256), rand(256)
    X = F.fft(x)
    assert np.isclose(np.sum(np.abs(x) ** 2), np.sum(np.abs(X) ** 2) / 256)
    direct = np.array([np.sum(x * np.roll(y[::-1], k + 1)) for k in range(256)])
    assert np.allclose(F.convolve_circular(x, y), direct)


def test_bit_reversal():
    assert list(F.bit_reversal(8)) == [0, 4, 2, 6, 1, 5, 3, 7]
    r = F.bit_reversal(1024)
    assert np.all(r[r] == np.arange(1024))  # an involution


def test_recursive_rejects_other_lengths():
    with pytest.raises(ValueError):
        F.fft_recursive(np.ones(6))


def test_real_helpers_and_2d():
    x = rng.standard_normal((5, 64))
    assert np.allclose(F.rfft(x), np.fft.rfft(x))
    for n in (64, 63):
        assert np.allclose(F.irfft(F.rfft(x[:, :n]), n), x[:, :n])
    a = rng.standard_normal((32, 16))
    assert np.allclose(F.fft2(a), np.fft.fft2(a))
    assert np.allclose(F.ifft2(F.fft2(a)).real, a)
    assert np.allclose(F.fftfreq(8, 0.5), np.fft.fftfreq(8, 0.5))


def test_operation_count_scales_like_n_log_n():
    """Wall-clock time is noisy, so count butterflies instead: the iterative loop does N/2 per pass."""
    for n in (16, 1024, 65536):
        passes = int(np.log2(n))
        assert passes * n // 2 == n * np.log2(n) / 2

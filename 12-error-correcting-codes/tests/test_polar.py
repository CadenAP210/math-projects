import numpy as np

from codes import ldpc, polar


def test_transform_is_its_own_inverse_and_matches_the_kronecker_matrix():
    F = np.array([[1, 0], [1, 1]], np.uint8)
    G = F
    for _ in range(3):
        G = np.kron(G, F) % 2
    u = np.random.default_rng(0).integers(0, 2, (20, 16)).astype(np.uint8)
    # Our natural-order recursion is u·G with G = F^{⊗4} read with the halves swapped at every level.
    x = polar.transform(u)
    assert (polar.transform(x) == u).all()
    Gn = np.eye(16, dtype=np.uint8)
    Gn = polar.transform(Gn)
    assert ((u.astype(int) @ Gn) % 2 == x).all()
    assert sorted(Gn.sum(1)) == sorted(G.sum(1))  # same row weights as Arıkan's matrix


def test_channels_polarise_and_the_mean_is_conserved():
    logz = polar.bhattacharyya(1024, 2.0, 0.5)
    z = np.exp(logz)
    assert (z < 1e-3).mean() > 0.3 and (z > 0.5).mean() > 0.25
    # Each split sends z to 2z − z² and z², which add to 2z: polarising moves quality, it doesn't make it.
    assert np.isclose(z.mean(), np.exp(-0.5 * 10 ** 0.2))


def test_noiseless_round_trip_and_frozen_count():
    code = polar.make(256, 128)
    assert code.frozen.sum() == 128
    msg = np.random.default_rng(1).integers(0, 2, (30, 128)).astype(np.uint8)
    cw = polar.encode(code, msg)
    assert (polar.decode(code, 8.0 * (1 - 2 * cw.astype(float))) == msg).all()


def test_successive_cancellation_corrects_noise():
    code = polar.make(1024, 512, 2.5)
    rng = np.random.default_rng(4)
    msg = rng.integers(0, 2, (200, 512)).astype(np.uint8)
    llr = ldpc.bpsk_awgn(polar.encode(code, msg), 3.5, code.rate, rng)
    assert ((llr < 0) != polar.encode(code, msg)).mean() > 0.01
    assert (polar.decode(code, llr) != msg).mean() < 1e-3

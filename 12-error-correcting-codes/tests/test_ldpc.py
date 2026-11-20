import numpy as np
import pytest

from codes import ldpc


@pytest.fixture(scope="module")
def code():
    return ldpc.make(504, seed=1)


def test_regular_graph_without_four_cycles(code):
    H = code.H.astype(int)
    assert (H.sum(0) == 3).all() and (H.sum(1) == 6).all()
    overlap = H @ H.T
    np.fill_diagonal(overlap, 0)
    assert overlap.max() <= 1


def test_generator_spans_the_null_space(code):
    assert not ((code.G.astype(int) @ code.H.T) % 2).any()
    assert code.k == code.n - np.linalg.matrix_rank(code.H.astype(float))
    msg = np.random.default_rng(0).integers(0, 2, (5, code.k))
    assert (ldpc.encode(code, msg)[:, code.info] == msg).all()  # systematic


def test_noiseless_and_low_noise_decode_exactly(code):
    rng = np.random.default_rng(2)
    msg = rng.integers(0, 2, (40, code.k))
    cw = ldpc.encode(code, msg)
    hard, used = ldpc.decode(code, ldpc.bpsk_awgn(cw, 4.0, code.rate, rng))
    assert (hard == cw).all()
    assert used.max() <= 10


def test_belief_propagation_beats_hard_decisions(code):
    rng = np.random.default_rng(3)
    cw = ldpc.encode(code, rng.integers(0, 2, (100, code.k)))
    llr = ldpc.bpsk_awgn(cw, 2.0, code.rate, rng)
    raw = ((llr < 0) != cw).mean()
    hard, _ = ldpc.decode(code, llr)
    assert raw > 0.03
    assert (hard != cw).mean() < raw / 20


def test_check_messages_match_the_exact_tanh_rule():
    # One check over three bits: the message to bit 0 is 2·atanh(tanh(a/2)·tanh(b/2)).
    H = np.array([[1, 1, 1]], np.uint8)
    code = ldpc.LDPC(H, np.zeros((0, 3), np.uint8), np.array([], int), *map(np.asarray, np.nonzero(H)))
    llr = np.array([[0.0, 1.3, -0.7]])
    hard, _ = ldpc.decode(code, llr, iterations=1)
    expected = 2 * np.arctanh(np.tanh(0.65) * np.tanh(-0.35))
    assert hard[0, 0] == (expected < 0)

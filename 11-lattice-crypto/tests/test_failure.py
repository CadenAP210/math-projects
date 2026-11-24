import os

import numpy as np
import pytest

from lattice import kyber
from lattice.failure import binomial, coefficient_law, failure_probability, rounding

# FIPS 203, Table 1: decryption failure rate
PUBLISHED = {"ML-KEM-512": -138.8, "ML-KEM-768": -164.8, "ML-KEM-1024": -174.8}


@pytest.mark.parametrize("eta", [2, 3])
def test_binomial_law(eta):
    b = binomial(eta)
    assert b.p.sum() == pytest.approx(1)
    assert b.variance() == pytest.approx(eta / 2)


@pytest.mark.parametrize("d", [4, 5, 10, 11])
def test_rounding_law(d):
    r = rounding(d)
    assert r.p.sum() == pytest.approx(1)
    assert abs((r.p * r.support).sum()) < 0.5


@pytest.mark.parametrize("p", list(kyber.PARAMS.values()), ids=lambda p: p.name)
def test_reproduces_published_failure_rates(p):
    r = failure_probability(p)
    assert abs(r["log2"] - PUBLISHED[p.name]) < 0.5


def test_law_matches_real_decryption_noise():
    p = kyber.ML_KEM_512
    ek, dk = kyber.keygen(p, os.urandom(64))
    errs = []
    for _ in range(80):
        m = os.urandom(32)
        _, r = kyber.G(m + kyber.H(ek))
        det = {}
        kyber.kpke_decrypt(p, dk[: 384 * p.k], kyber.kpke_encrypt(p, ek, m, r), det)
        mu = kyber.decompress(kyber.byte_decode(m, 1), 1)
        x = (det["w"] - mu) % kyber.Q
        errs.append(np.where(x > kyber.Q // 2, x - kyber.Q, x))
    e = np.concatenate(errs)
    assert e.std() == pytest.approx(np.sqrt(coefficient_law(p).variance()), rel=0.05)
    assert np.abs(e).max() < kyber.Q / 4

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from lattice import kyber
from lattice.ntt import schoolbook

VECTORS = json.loads((Path(__file__).parent / "vectors" / "mlkem_openssl.json").read_text())["vectors"]


def test_zeta_is_a_primitive_256th_root():
    assert pow(17, 256, 3329) == 1 and pow(17, 128, 3329) == 3328


def test_ntt_round_trip_and_products():
    rng = np.random.default_rng(0)
    for _ in range(5):
        f, g = rng.integers(0, kyber.Q, 256), rng.integers(0, kyber.Q, 256)
        assert np.array_equal(kyber.ntt_inv(kyber.ntt(f)), f)
        h = kyber.ntt_inv(kyber.multiply_ntts(kyber.ntt(f), kyber.ntt(g)))
        assert np.array_equal(h, schoolbook(f, g, kyber.Q))


@pytest.mark.parametrize("d", [1, 4, 5, 10, 11])
def test_compression_error_is_bounded(d):
    x = np.arange(kyber.Q)
    y = kyber.compress(x, d)
    assert y.min() >= 0 and y.max() < 2**d
    err = (kyber.decompress(y, d) - x) % kyber.Q
    err = np.where(err > kyber.Q // 2, err - kyber.Q, err)
    assert np.abs(err).max() <= round(kyber.Q / 2 ** (d + 1))
    # decompress then compress is the identity on d-bit values
    assert np.array_equal(kyber.compress(kyber.decompress(np.arange(2**d), d), d), np.arange(2**d))


@pytest.mark.parametrize("d", [1, 4, 10, 11, 12])
def test_byte_encoding_round_trip(d):
    m = kyber.Q if d == 12 else 2**d
    F = np.random.default_rng(d).integers(0, m, 256)
    B = kyber.byte_encode(F, d)
    assert len(B) == 32 * d
    assert np.array_equal(kyber.byte_decode(B, d), F)


@pytest.mark.parametrize("p", list(kyber.PARAMS.values()), ids=lambda p: p.name)
def test_round_trip_and_sizes(p):
    for _ in range(3):
        ek, dk = kyber.keygen(p)
        K, c = kyber.encaps(p, ek)
        assert (len(ek), len(dk), len(c)) == (p.ek_bytes, p.dk_bytes, p.ct_bytes)
        assert kyber.decaps(p, dk, c) == K


@pytest.mark.parametrize("v", VECTORS, ids=lambda v: f"{v['set']}-{v['seed'][:6]}")
def test_matches_openssl(v):
    p = kyber.PARAMS[v["set"]]
    ek, dk = kyber.keygen(p, bytes.fromhex(v["seed"]))
    assert hashlib.sha3_256(ek).hexdigest() == v["ek_sha3_256"]
    K, c = kyber.encaps(p, ek, bytes.fromhex(v["m"]))
    assert c.hex() == v["ct"]
    assert K.hex() == v["ss"]
    assert kyber.decaps(p, dk, bytes.fromhex(v["ct"])).hex() == v["ss"]
    # a flipped bit is caught by re-encryption and answered with J(z ‖ c), exactly as OpenSSL does
    assert kyber.decaps(p, dk, bytes.fromhex(v["tampered_ct"])).hex() == v["rejection_ss"]


def test_implicit_rejection_value():
    p = kyber.ML_KEM_768
    ek, dk = kyber.keygen(p)
    K, c = kyber.encaps(p, ek)
    bad = bytes([c[0] ^ 1]) + c[1:]
    z = dk[-32:]
    assert kyber.decaps(p, dk, bad) == kyber.J(z + bad) != K


def test_input_checks():
    p = kyber.ML_KEM_512
    ek, dk = kyber.keygen(p)
    raw = bytearray(ek)
    raw[0], raw[1] = 0xFF, raw[1] | 0x0F  # first coefficient becomes ≥ q
    with pytest.raises(ValueError):
        kyber.encaps(p, bytes(raw))
    with pytest.raises(ValueError):
        kyber.decaps(p, dk[:-1], bytes(p.ct_bytes))
    tampered = bytearray(dk)
    tampered[800] ^= 1  # inside the stored ek, so H(ek) no longer matches
    with pytest.raises(ValueError):
        kyber.decaps(p, bytes(tampered), bytes(p.ct_bytes))


def test_cpa_decryption_recovers_the_message():
    p = kyber.ML_KEM_1024
    ek, dk = kyber.kpke_keygen(p, os.urandom(32))
    m = os.urandom(32)
    assert kyber.kpke_decrypt(p, dk, kyber.kpke_encrypt(p, ek, m, os.urandom(32))) == m

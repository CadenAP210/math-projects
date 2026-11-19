import hashlib
import random

import pytest
from conftest import wycheproof

from ecc import der, ecdsa
from ecc.curve import P256, SECP256K1, InvalidPoint, decode_point, mul, neg

CURVES = {"secp256k1": SECP256K1, "secp256r1": P256}

# RFC 6979 appendix A.2.5: NIST P-256 with a fixed key; deterministic k, r and s.
RFC_KEY = 0xC9AFA9D845BA75166B5C215767B1D6934E50C3DB36E89B127B8A622B120F6721
RFC6979 = [
    ("sha1", b"sample", "882905F1227FD620FBF2ABF21244F0BA83D0DC3A9103DBBEE43A1FB858109DB4",
     "61340C88C3AAEBEB4F6D667F672CA9759A6CCAA9FA8811313039EE4A35471D32",
     "6D7F147DAC089441BB2E2FE8F7A3FA264B9C475098FDCF6E00D7C996E1B8B7EB"),
    ("sha256", b"sample", "A6E3C57DD01ABE90086538398355DD4C3B17AA873382B0F24D6129493D8AAD60",
     "EFD48B2AACB6A8FD1140DD9CD45E81D69D2C877B56AAF991C34D0EA84EAF3716",
     "F7CB1C942D657C41D436C7A1B6E29F65F3E900DBB9AFF4064DC4AB2F843ACDA8"),
    ("sha512", b"sample", "5FA81C63109BADB88C1F367B47DA606DA28CAD69AA22C4FE6AD7DF73A7173AA5",
     "8496A60B5E9B47C825488827E0495B0E3FA109EC4568FD3F8D1097678EB97F00",
     "2362AB1ADBE2B8ADF9CB9EDAB740EA6049C028114F2460F96554F61FAE3302FE"),
    ("sha256", b"test", "D16B6AE827F17175E040871A1C7EC3500192C4C92677336EC2537ACAEE0008E0",
     "F1ABB023518351CD71D881567B1EA663ED3EFCF6C5132B354F28D3B0B7D38367",
     "019F4113742A2B14BD25926B49C649155F267E60D3814B4C0CC84250E46F0083"),
    ("sha384", b"test", "16AEFFA357260B04B1DD199693960740066C1A8F3E8EDD79070AA914D361B3B8",
     "83910E8B48BB0C74244EBDF7F07A1C5413D61472BD941EF3920E623FBCCEBEB6",
     "8DDBEC54CF8CD5874883841D712142A56A8D0F218F5003CB0296B6B509619F2C"),
]


@pytest.mark.parametrize("hash_name,msg,k,r,s", RFC6979)
def test_rfc6979_vectors(hash_name, msg, k, r, s):
    hashfn = getattr(hashlib, hash_name)
    digest = hashfn(msg).digest()
    assert ecdsa.rfc6979_nonce(P256, RFC_KEY, digest, hashfn) == int(k, 16)
    sig = ecdsa.sign(P256, RFC_KEY, digest, k=int(k, 16))
    assert sig == (int(r, 16), int(s, 16))
    assert ecdsa.verify(P256, mul(P256, RFC_KEY, P256.G), digest, sig)


@pytest.mark.parametrize("name", CURVES)
def test_wycheproof_ecdsa(name):
    C, data = CURVES[name], wycheproof(f"ecdsa_{name}_sha256_test.json")
    checked = 0
    for group in data["testGroups"]:
        Q = decode_point(C, bytes.fromhex(group["publicKey"]["uncompressed"]))
        for tc in group["tests"]:
            ok = ecdsa.verify_der(C, Q, bytes.fromhex(tc["msg"]), bytes.fromhex(tc["sig"]))
            if tc["result"] != "acceptable":
                assert ok == (tc["result"] == "valid"), (tc["tcId"], tc["comment"])
                checked += 1
    assert checked > 450


@pytest.mark.parametrize("name", CURVES)
def test_wycheproof_ecdh(name):
    C, data = CURVES[name], wycheproof(f"ecdh_{name}_test.json")
    checked = 0
    for group in data["testGroups"]:
        for tc in group["tests"]:
            try:
                ok = ecdsa.ecdh_from_spki(C, int(tc["private"], 16), bytes.fromhex(tc["public"])).hex() == tc["shared"]
            except ValueError:  # DerError and InvalidPoint are both ValueErrors
                ok = False
            if tc["result"] != "acceptable":
                assert ok == (tc["result"] == "valid"), (tc["tcId"], tc["comment"])
                checked += 1
    assert checked > 350


@pytest.mark.parametrize("C", [SECP256K1, P256])
def test_sign_verify_round_trip_and_tamper(C):
    d, Q = ecdsa.keypair(C, 0xC0FFEE)
    digest = hashlib.sha256(b"attack at dawn").digest()
    sig = ecdsa.sign(C, d, digest)
    assert ecdsa.verify(C, Q, digest, sig)
    assert not ecdsa.verify(C, Q, hashlib.sha256(b"attack at dusk").digest(), sig)
    assert not ecdsa.verify(C, Q, digest, (sig[0], sig[1] ^ 1))
    assert not ecdsa.verify(C, mul(C, d + 1, C.G), digest, sig)


def test_both_s_and_minus_s_verify_which_is_why_bitcoin_requires_low_s():
    C = SECP256K1
    d, Q = ecdsa.keypair(C, 12345)
    digest = hashlib.sha256(b"m").digest()
    r, s = ecdsa.sign(C, d, digest)
    assert ecdsa.verify(C, Q, digest, (r, C.n - s))
    assert ecdsa.sign(C, d, digest, low_s=True)[1] <= C.n // 2


def test_psychic_signature_is_rejected():
    """CVE-2022-21449: Java accepted r = s = 0 for any message and key."""
    d, Q = ecdsa.keypair(P256, 99)
    digest = hashlib.sha256(b"anything").digest()
    assert not ecdsa.verify(P256, Q, digest, (0, 0))
    assert not ecdsa.verify(P256, Q, digest, (P256.n, P256.n))
    assert not ecdsa.verify_der(P256, Q, b"anything", der.encode_signature(0, 0))


def test_ecdh_agreement_and_invalid_point():
    for C in (SECP256K1, P256):
        a, A = ecdsa.keypair(C, 1111)
        b, B = ecdsa.keypair(C, 2222)
        assert ecdsa.ecdh(C, a, B) == ecdsa.ecdh(C, b, A)
        with pytest.raises(InvalidPoint):
            ecdsa.ecdh(C, a, (A[0], (A[1] + 1) % C.p))


def test_der_round_trip_and_strictness():
    rng = random.Random(4)
    for _ in range(200):
        r, s = rng.getrandbits(rng.choice([8, 255, 256])) or 1, rng.getrandbits(256) or 1
        assert der.decode_signature(der.encode_signature(r, s)) == (r, s)
    good = der.encode_signature(5, 7)
    for bad in (good + b"\x00", b"\x30\x07\x02\x02\x00\x05\x02\x01\x07", b"\x30\x06\x02\x01\x85\x02\x01\x07",
                b"\x30\x81\x06\x02\x01\x05\x02\x01\x07"):
        with pytest.raises(der.DerError):
            der.decode_signature(bad)


# ---------- cross-checks against an independent implementation ----------

cryptography = pytest.importorskip("cryptography")
from cryptography.exceptions import InvalidSignature  # noqa: E402
from cryptography.hazmat.primitives import hashes, serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ec  # noqa: E402

LIB_CURVES = {"secp256k1": (SECP256K1, ec.SECP256K1()), "P-256": (P256, ec.SECP256R1())}


@pytest.mark.parametrize("name", LIB_CURVES)
def test_our_signatures_verify_in_openssl(name):
    C, lib_curve = LIB_CURVES[name]
    for seed in range(5):
        d, Q = ecdsa.keypair(C, 10**20 + seed)
        msg = f"message {seed}".encode()
        sig = der.encode_signature(*ecdsa.sign(C, d, hashlib.sha256(msg).digest()))
        theirs = ec.EllipticCurvePublicNumbers(Q[0], Q[1], lib_curve).public_key()
        theirs.verify(sig, msg, ec.ECDSA(hashes.SHA256()))  # raises if invalid
        with pytest.raises(InvalidSignature):
            theirs.verify(sig, msg + b"!", ec.ECDSA(hashes.SHA256()))


@pytest.mark.parametrize("name", LIB_CURVES)
def test_openssl_signatures_verify_here_and_keys_and_ecdh_agree(name):
    C, lib_curve = LIB_CURVES[name]
    for _ in range(5):
        key = ec.generate_private_key(lib_curve)
        nums = key.public_key().public_numbers()
        d = key.private_numbers().private_value
        assert mul(C, d, C.G) == (nums.x, nums.y)
        msg = b"cross-check"
        assert ecdsa.verify_der(C, (nums.x, nums.y), msg, key.sign(msg, ec.ECDSA(hashes.SHA256())))
        other = ec.generate_private_key(lib_curve)
        on = other.public_key().public_numbers()
        assert ecdsa.ecdh(C, d, (on.x, on.y)) == key.exchange(ec.ECDH(), other.public_key())
        raw = key.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.CompressedPoint)
        assert decode_point(C, raw) == (nums.x, nums.y)
        assert neg(C, (nums.x, nums.y))[1] == C.p - nums.y

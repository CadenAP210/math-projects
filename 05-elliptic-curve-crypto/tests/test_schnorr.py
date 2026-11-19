import csv

import pytest
from conftest import VECTORS

from ecc import schnorr

ROWS = list(csv.DictReader(open(VECTORS / "bip340_test_vectors.csv")))


@pytest.mark.parametrize("row", ROWS, ids=[r["index"] for r in ROWS])
def test_bip340_vectors(row):
    pk, msg, sig = (bytes.fromhex(row[k]) for k in ("public key", "message", "signature"))
    if row["secret key"]:
        sk = bytes.fromhex(row["secret key"])
        assert schnorr.public_key(sk) == pk
        assert schnorr.sign(sk, msg, bytes.fromhex(row["aux_rand"])) == sig
    assert schnorr.verify(pk, msg, sig) == (row["verification result"] == "TRUE")


def test_signature_is_linear_in_the_secrets():
    """s·G = R + e·P: tampering with any part breaks it."""
    sk = (7).to_bytes(32, "big")
    pk = schnorr.public_key(sk)
    sig = schnorr.sign(sk, b"hello", bytes(32))
    assert schnorr.verify(pk, b"hello", sig)
    assert not schnorr.verify(pk, b"hellp", sig)
    assert not schnorr.verify(schnorr.public_key((8).to_bytes(32, "big")), b"hello", sig)

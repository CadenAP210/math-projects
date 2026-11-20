import random

import pytest

from codes import rs


def test_qr_hello_world_check_codewords():
    # "HELLO WORLD" as a version 1-M QR code (thonky.com's worked example).
    data = [32, 91, 11, 120, 209, 114, 220, 77, 67, 64, 236, 17, 236, 17, 236, 17]
    assert rs.encode(data, 10)[16:] == [196, 35, 39, 119, 235, 215, 231, 226, 93, 23]


def test_iso_18004_annex_example():
    # "01234567" at version 1-M, from the worked example in ISO/IEC 18004.
    data = [0x10, 0x20, 0x0C, 0x56, 0x61, 0x80] + [0xEC, 0x11] * 5
    assert rs.encode(data, 10)[16:] == [0xA5, 0x24, 0xD4, 0xC1, 0xED, 0x36, 0xC7, 0x87, 0x2C, 0x55]


@pytest.mark.parametrize("fcr", [0, 1])
def test_corrects_any_mix_up_to_the_singleton_bound(fcr):
    rng = random.Random(fcr)
    for _ in range(1500):
        n = rng.randint(10, 255)
        nsym = rng.randint(2, min(40, n - 1))
        msg = [rng.randrange(256) for _ in range(n - nsym)]
        word = rs.encode(msg, nsym, fcr)
        assert not any(rs.syndromes(word, nsym, fcr))
        f = rng.randint(0, nsym)
        e = (nsym - f) // 2
        where = rng.sample(range(n), e + f)
        received = list(word)
        for i in where:
            received[i] ^= rng.randrange(1, 256)
        out = rs.decode(received, nsym, fcr, erasures=where[:f])
        assert out.message == msg
        assert sorted(out.errors) == sorted(where[f:])


def test_one_error_too_many_is_detected_not_miscorrected_usually():
    rng = random.Random(5)
    detected = 0
    for _ in range(500):
        msg = [rng.randrange(256) for _ in range(30)]
        received = rs.encode(msg, 10)
        for i in rng.sample(range(40), 6):
            received[i] ^= rng.randrange(1, 256)
        try:
            assert rs.decode(received, 10).message != msg
        except rs.DecodeError:
            detected += 1
    # Beyond the radius a decoder can land on a wrong codeword; for RS(40,30) that is very rare.
    assert detected >= 495


def test_too_many_erasures_is_refused():
    with pytest.raises(rs.DecodeError):
        rs.decode(rs.encode([1, 2, 3], 4), 4, erasures=[0, 1, 2, 3, 4])

import random

import numpy as np
import pytest

from codes import qr, reader, synth


def shoot(sym, seed, angle=None, tilt=0.2, damage=None, out=480, **kw):
    rng = np.random.default_rng(seed)
    corners = synth.corners_for(rng, out, rng.uniform(0, 360) if angle is None else angle, tilt)
    dmg = damage(corners) if damage else None
    return synth.photograph(sym.modules, corners, out=out, rng=rng, damage=dmg, **kw), corners


@pytest.mark.parametrize("version", range(1, 11))
def test_reads_tilted_rotated_photos_of_every_version(version):
    rng = random.Random(version)
    for trial in range(3):
        level = "LMQH"[trial]
        room = qr.data_capacity(version, level) - 3
        text = "".join(rng.choice("abcdefgh0123") for _ in range(rng.randint(room // 2, room)))
        sym = qr.encode(text, level, version=version)
        img, _ = shoot(sym, seed=100 * version + trial)
        result, loc = reader.read(img)
        assert result.text.decode() == text
        assert loc.version == version


def test_outline_lands_on_the_true_corners():
    sym = qr.encode("corners", "M", version=4)
    img, corners = shoot(sym, seed=3, tilt=0.25)
    _, loc = reader.read(img)
    found = np.array(loc.corners)
    # Same corners, possibly listed from a different starting corner if the reader saw it mirrored.
    errors = min(np.abs(np.roll(found, k, 0) - corners).max() for k in range(4))
    assert errors < 3.0


def test_reads_through_a_coffee_stain():
    sym = qr.encode("https://example.org/stain", "H", version=5)
    img, _ = shoot(sym, seed=8, damage=lambda c: synth.stain(480, c.mean(0) + [25, -10], 60, 0.9))
    result, _ = reader.read(img)
    assert result.text == b"https://example.org/stain"
    assert sum(result.block_errors) > 0  # the stain really did cost something


def test_unsure_modules_become_erasures():
    sym = qr.encode("https://example.org/scratch", "Q", version=3)
    img, _ = shoot(sym, seed=4, damage=lambda c: synth.scratch(480, c[0] + (c[2] - c[0]) * 0.2,
                                                                   c[0] + (c[2] - c[0]) * 0.8, 7))
    result, _ = reader.read(img)
    assert result.text == b"https://example.org/scratch"


def test_blank_page_says_what_is_missing():
    with pytest.raises(reader.NotFound, match="finder"):
        reader.read(np.full((200, 200), 230.0))


def test_independent_reader_opencv_reads_our_codes():
    cv2 = pytest.importorskip("cv2")
    rng = random.Random(0)
    det = cv2.QRCodeDetector()
    read = 0
    for i in range(40):
        text = "".join(rng.choice("abcdefghijklmnop0123456789") for _ in range(rng.randint(5, 120)))
        sym = qr.encode(text, "LMQH"[i % 4])
        m = np.pad(np.array(sym.modules, np.uint8), 4)
        img = (np.kron(1 - m, np.ones((8, 8), np.uint8)) * 255).astype(np.uint8)
        read += det.detectAndDecode(img)[0] == text
    # OpenCV's detector misses a few perfectly valid symbols; segno's codes fare the same way.
    assert read >= 37

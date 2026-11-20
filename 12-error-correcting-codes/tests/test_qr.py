import json
import random
from pathlib import Path

import pytest

from codes import qr

VECTORS = json.loads((Path(__file__).parent / "vectors" / "segno_qr.json").read_text())["codes"]


def matrix(rows):
    return [[c == "1" for c in row] for row in rows]


def test_block_table_fills_every_data_module():
    # The codeword count per version must exactly use the modules left over by the function patterns.
    for v in range(1, qr.MAX_VERSION + 1):
        for level in "LMQH":
            ec, sizes = qr.block_layout(v, level)
            assert sum(sizes) + ec * len(sizes) == qr.raw_data_modules(v) // 8
            assert len(qr.Grid(v).data_positions()) == qr.raw_data_modules(v)


def test_format_and_version_bch_codes():
    # Spot values from the standard's tables.
    assert qr.format_bits("M", 0) == 0b101010000010010
    assert qr.format_bits("L", 4) == 0b110011000101111
    assert qr.version_bits(7) == 0b000111110010010100
    words = list(qr.FORMAT_CODEWORDS)
    assert min(bin(a ^ b).count("1") for a in words for b in words if a != b) == 7


@pytest.mark.parametrize("case", VECTORS, ids=lambda c: f"v{c['version']}{c['level']}-{c['mode']}")
def test_symbol_construction_matches_segno_bit_for_bit(case):
    # segno's data codewords, run through our Reed–Solomon, interleaving, placement, masking and format
    # bits, must rebuild segno's symbol exactly. (Comparing whole encodes would trip on a segno quirk: it
    # always appends at least one padding bit, so when the terminator already ends on a byte boundary it
    # adds a stray zero byte. ISO 18004 §7.4.10 pads only when the stream doesn't end on a boundary.)
    theirs = matrix(case["rows"])
    data = qr.decode_modules(theirs).data_codewords
    assert qr.place(data, case["version"], case["level"], case["mask"]).modules == theirs


def test_byte_mode_bitstream_matches_iso_layout():
    # mode 0100, 8-bit count, data, 4-bit terminator, then 0xEC 0x11 pad codewords.
    words = qr._bitstream(b"hello world", 1, qr.data_capacity(1, "M"))
    assert words[:13] == [64, 182, 134, 86, 198, 198, 242, 7, 118, 247, 38, 198, 64]
    assert words[13:] == [0xEC, 0x11, 0xEC]


@pytest.mark.parametrize("case", VECTORS, ids=lambda c: f"v{c['version']}{c['level']}-{c['mode']}")
def test_decoder_reads_segno_codes_in_every_mode(case):
    out = qr.decode_modules(matrix(case["rows"]))
    assert out.text.decode() == case["text"]
    assert out.version == case["version"] and out.level == case["level"] and out.mask == case["mask"]
    assert sum(out.block_errors) == 0


def test_mask_choice_minimises_the_penalty():
    sym = qr.encode("penalty check", "Q")
    scores = [qr.penalty(qr.encode("penalty check", "Q", version=sym.version, mask=m).modules) for m in range(8)]
    assert scores[sym.mask] == min(scores)


def test_damage_up_to_capacity_is_corrected_and_flagged_damage_goes_twice_as_far():
    rng = random.Random(3)
    for level in "LMQH":
        sym = qr.encode("https://example.org/reed-solomon", level, version=4)
        grid = qr.Grid(4)
        positions = grid.data_positions()
        ec, sizes = qr.block_layout(4, level)
        n_words = sum(sizes) + ec * len(sizes)
        # Codeword i (in interleaved order) occupies modules 8i … 8i+7.
        owner = [j for i in range(max(sizes)) for j, s in enumerate(sizes) if i < s]
        owner += [j for _ in range(ec) for j in range(len(sizes))]

        def damage(per_block, flag):
            mods = [row[:] for row in sym.modules]
            unsure = [[False] * len(mods) for _ in mods]
            for b in range(len(sizes)):
                words = rng.sample([i for i in range(n_words) if owner[i] == b], per_block)
                for i in words:
                    r, c = positions[8 * i + rng.randrange(8)]
                    mods[r][c] = not mods[r][c]
                    if flag:
                        for k in range(8):
                            rr, cc = positions[8 * i + k]
                            unsure[rr][cc] = True
            return qr.decode_modules(mods, unsure if flag else None)

        assert damage(ec // 2, flag=False).text == b"https://example.org/reed-solomon"
        assert damage(ec, flag=True).text == b"https://example.org/reed-solomon"
        with pytest.raises(Exception):
            damage(ec // 2 + 2, flag=False)


def test_long_messages_pick_the_smallest_version_that_fits():
    assert qr.encode("x" * 17, "L").version == 1
    assert qr.encode("x" * 18, "L").version == 2
    with pytest.raises(qr.QRError):
        qr.encode("x" * 1000, "H")

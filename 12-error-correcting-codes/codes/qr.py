"""QR codes, versions 1–10, on top of the Reed–Solomon codec (ISO/IEC 18004).

The symbol is a square of 17 + 4v modules. Three finder patterns and the timing lines are fixed; the rest
carries the data codewords followed by Reed–Solomon check codewords, split into blocks and interleaved, so a
scratch or stain spreads its damage over every block instead of overwhelming one. Format information (the
error-correction level and mask) is protected separately by a BCH(15, 5) code, version information (v ≥ 7)
by a BCH(18, 6) code.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import rs

# Per version and level: (check codewords per block, [(number of blocks, data codewords per block), ...]).
BLOCKS = {
    1: {"L": (7, [(1, 19)]), "M": (10, [(1, 16)]), "Q": (13, [(1, 13)]), "H": (17, [(1, 9)])},
    2: {"L": (10, [(1, 34)]), "M": (16, [(1, 28)]), "Q": (22, [(1, 22)]), "H": (28, [(1, 16)])},
    3: {"L": (15, [(1, 55)]), "M": (26, [(1, 44)]), "Q": (18, [(2, 17)]), "H": (22, [(2, 13)])},
    4: {"L": (20, [(1, 80)]), "M": (18, [(2, 32)]), "Q": (26, [(2, 24)]), "H": (16, [(4, 9)])},
    5: {"L": (26, [(1, 108)]), "M": (24, [(2, 43)]), "Q": (18, [(2, 15), (2, 16)]), "H": (22, [(2, 11), (2, 12)])},
    6: {"L": (18, [(2, 68)]), "M": (16, [(4, 27)]), "Q": (24, [(4, 19)]), "H": (28, [(4, 15)])},
    7: {"L": (20, [(2, 78)]), "M": (18, [(4, 31)]), "Q": (18, [(2, 14), (4, 15)]), "H": (26, [(4, 13), (1, 14)])},
    8: {"L": (24, [(2, 97)]), "M": (22, [(2, 38), (2, 39)]), "Q": (22, [(4, 18), (2, 19)]), "H": (26, [(4, 14), (2, 15)])},
    9: {"L": (30, [(2, 116)]), "M": (22, [(3, 36), (2, 37)]), "Q": (20, [(4, 16), (4, 17)]), "H": (24, [(4, 12), (4, 13)])},
    10: {"L": (18, [(2, 68), (2, 69)]), "M": (26, [(4, 43), (1, 44)]), "Q": (24, [(6, 19), (2, 20)]), "H": (28, [(6, 15), (2, 16)])},
}
ALIGNMENT = {1: [], 2: [6, 18], 3: [6, 22], 4: [6, 26], 5: [6, 30], 6: [6, 34], 7: [6, 22, 38], 8: [6, 24, 42],
             9: [6, 26, 46], 10: [6, 28, 50]}
LEVEL_BITS = {"L": 1, "M": 0, "Q": 3, "H": 2}
LEVEL_FROM_BITS = {v: k for k, v in LEVEL_BITS.items()}
MAX_VERSION = 10


class QRError(ValueError):
    pass


def size_of(version: int) -> int:
    return 17 + 4 * version


def raw_data_modules(version: int) -> int:
    """Modules left for codewords after every function pattern, counted from the geometry alone."""
    v = version
    n = (16 * v + 128) * v + 64
    if v >= 2:
        k = v // 7 + 2
        n -= (25 * k - 10) * k - 55
        if v >= 7:
            n -= 36
    return n


def block_layout(version: int, level: str) -> tuple[int, list[int]]:
    ec, groups = BLOCKS[version][level]
    return ec, [data for count, data in groups for _ in range(count)]


def data_capacity(version: int, level: str) -> int:
    return sum(block_layout(version, level)[1])


# ---------- BCH codes for format and version information ----------

def _bch(value: int, data_bits: int, generator: int, gen_degree: int) -> int:
    rem = value << gen_degree
    for i in range(data_bits + gen_degree - 1, gen_degree - 1, -1):
        if rem >> i & 1:
            rem ^= generator << (i - gen_degree)
    return value << gen_degree | rem


def format_bits(level: str, mask: int) -> int:
    return _bch(LEVEL_BITS[level] << 3 | mask, 5, 0x537, 10) ^ 0x5412


def version_bits(version: int) -> int:
    return _bch(version, 6, 0x1F25, 12)


FORMAT_CODEWORDS = {format_bits(lv, m): (lv, m) for lv in "LMQH" for m in range(8)}
VERSION_CODEWORDS = {version_bits(v): v for v in range(7, MAX_VERSION + 1)}


def nearest(word: int, table: dict) -> tuple[object, int]:
    """Minimum-distance decoding: the valid codeword closest in Hamming distance."""
    best = min(table, key=lambda c: bin(c ^ word).count("1"))
    return table[best], bin(best ^ word).count("1")


# ---------- the symbol's fixed structure ----------

MASKS = [
    lambda r, c: (r + c) % 2 == 0,
    lambda r, c: r % 2 == 0,
    lambda r, c: c % 3 == 0,
    lambda r, c: (r + c) % 3 == 0,
    lambda r, c: (r // 2 + c // 3) % 2 == 0,
    lambda r, c: (r * c) % 2 + (r * c) % 3 == 0,
    lambda r, c: ((r * c) % 2 + (r * c) % 3) % 2 == 0,
    lambda r, c: ((r + c) % 2 + (r * c) % 3) % 2 == 0,
]


class Grid:
    def __init__(self, version: int):
        self.version = version
        self.size = size_of(version)
        n = self.size
        self.dark = [[False] * n for _ in range(n)]
        self.fixed = [[False] * n for _ in range(n)]  # function patterns, never data
        self._draw_function_patterns()

    def set(self, r: int, c: int, dark: bool, fixed: bool = True) -> None:
        self.dark[r][c] = dark
        if fixed:
            self.fixed[r][c] = True

    def _draw_function_patterns(self) -> None:
        n = self.size
        for i in range(n):  # timing patterns
            self.set(6, i, i % 2 == 0)
            self.set(i, 6, i % 2 == 0)
        for r, c in ((3, 3), (3, n - 4), (n - 4, 3)):  # finder patterns with their light separators
            for dr in range(-4, 5):
                for dc in range(-4, 5):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < n and 0 <= cc < n:
                        d = max(abs(dr), abs(dc))
                        self.set(rr, cc, d not in (2, 4))
        pos = ALIGNMENT[self.version]
        for r in pos:
            for c in pos:
                if (r, c) in ((6, 6), (6, pos[-1]), (pos[-1], 6)):
                    continue  # would overlap a finder
                for dr in range(-2, 3):
                    for dc in range(-2, 3):
                        self.set(r + dr, c + dc, max(abs(dr), abs(dc)) != 1)
        self.draw_format(0)  # reserve the format areas; overwritten once the mask is chosen
        if self.version >= 7:
            bits = version_bits(self.version)
            for i in range(18):
                a, b = n - 11 + i % 3, i // 3
                self.set(b, a, bool(bits >> i & 1))
                self.set(a, b, bool(bits >> i & 1))

    def draw_format(self, bits: int) -> None:
        n = self.size
        bit = lambda i: bool(bits >> i & 1)  # noqa: E731
        for i in range(6):
            self.set(i, 8, bit(i))
        self.set(7, 8, bit(6))
        self.set(8, 8, bit(7))
        self.set(8, 7, bit(8))
        for i in range(9, 15):
            self.set(8, 14 - i, bit(i))
        for i in range(8):
            self.set(8, n - 1 - i, bit(i))
        for i in range(8, 15):
            self.set(n - 15 + i, 8, bit(i))
        self.set(n - 8, 8, True)  # the always-dark module

    def data_positions(self) -> list[tuple[int, int]]:
        """Non-function modules in placement order: two-column strips, zigzagging up then down from the
        bottom right, skipping the vertical timing column."""
        n, out = self.size, []
        right = n - 1
        while right >= 1:
            if right == 6:
                right = 5
            upward = (right + 1) & 2 == 0
            for vert in range(n):
                r = n - 1 - vert if upward else vert
                for c in (right, right - 1):
                    if not self.fixed[r][c]:
                        out.append((r, c))
            right -= 2
        return out


def read_format(modules: list[list[bool]]) -> tuple[str, int, int]:
    """Level and mask from both copies of the format bits; returns the copy with fewer bit errors."""
    n = len(modules)
    a = 0
    for i in range(6):
        a |= modules[i][8] << i
    a |= modules[7][8] << 6 | modules[8][8] << 7 | modules[8][7] << 8
    for i in range(9, 15):
        a |= modules[8][14 - i] << i
    b = 0
    for i in range(8):
        b |= modules[8][n - 1 - i] << i
    for i in range(8, 15):
        b |= modules[n - 15 + i][8] << i
    (lv1, m1), d1 = nearest(a, FORMAT_CODEWORDS)
    (lv2, m2), d2 = nearest(b, FORMAT_CODEWORDS)
    lv, m, d = (lv1, m1, d1) if d1 <= d2 else (lv2, m2, d2)
    if d > 3:
        raise QRError("format information is unreadable")
    return lv, m, d


# ---------- encoding ----------

def _bitstream(data: bytes, version: int, capacity: int) -> list[int]:
    bits: list[int] = []

    def put(value: int, length: int) -> None:
        bits.extend(value >> i & 1 for i in range(length - 1, -1, -1))

    put(0b0100, 4)  # byte mode
    put(len(data), 8 if version <= 9 else 16)
    for byte in data:
        put(byte, 8)
    limit = capacity * 8
    if len(bits) > limit:
        raise QRError("message too long for this version")
    bits.extend([0] * min(4, limit - len(bits)))  # terminator
    bits.extend([0] * (-len(bits) % 8))
    out = [int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, len(bits), 8)]
    for i in range(capacity - len(out)):  # alternating pad bytes fill the rest
        out.append((0xEC, 0x11)[i % 2])
    return out


def interleave(codewords: list[int], version: int, level: str) -> tuple[list[int], list[list[int]]]:
    """Split the data into blocks, add RS check symbols to each, and interleave column by column."""
    ec, sizes = block_layout(version, level)
    blocks, pos = [], 0
    for size in sizes:
        blocks.append(rs.encode(codewords[pos:pos + size], ec))
        pos += size
    out = []
    for i in range(max(sizes)):
        out.extend(b[i] for b, size in zip(blocks, sizes) if i < size)
    for i in range(ec):
        out.extend(b[size + i] for b, size in zip(blocks, sizes))
    return out, blocks


def penalty(m: list[list[bool]]) -> int:
    n, score = len(m), 0
    lines = m + [list(col) for col in zip(*m)]
    for line in lines:  # runs of five or more of one colour
        run = 1
        for i in range(1, n + 1):
            if i < n and line[i] == line[i - 1]:
                run += 1
            else:
                if run >= 5:
                    score += run - 2
                run = 1
        s = "".join("1" if x else "0" for x in line)  # finder-like 1:1:3:1:1 patterns with light space
        score += 40 * (s.count("10111010000") + s.count("00001011101"))
    for r in range(n - 1):  # 2×2 blocks of one colour
        for c in range(n - 1):
            if m[r][c] == m[r][c + 1] == m[r + 1][c] == m[r + 1][c + 1]:
                score += 3
    dark = sum(map(sum, m))
    score += 10 * (abs(dark * 20 - n * n * 10) // (n * n))
    return score


@dataclass
class Symbol:
    version: int
    level: str
    mask: int
    modules: list[list[bool]]
    blocks: list[list[int]]


def encode(data: bytes | str, level: str = "M", version: int | None = None, mask: int | None = None) -> Symbol:
    data = data.encode() if isinstance(data, str) else data
    if version is None:
        version = next((v for v in range(1, MAX_VERSION + 1)
                        if 4 + (8 if v <= 9 else 16) + 8 * len(data) <= 8 * data_capacity(v, level)), None)
        if version is None:
            raise QRError(f"{len(data)} bytes don't fit in a version {MAX_VERSION} code at level {level}")
    return place(_bitstream(data, version, data_capacity(version, level)), version, level, mask)


def place(codewords: list[int], version: int, level: str, mask: int | None = None) -> Symbol:
    """Build the symbol from its data codewords: add check symbols, interleave, lay out, and mask with
    the given pattern or, if none, the one the standard's penalty rules prefer."""
    stream, blocks = interleave(codewords, version, level)
    bits = [b >> (7 - i) & 1 for b in stream for i in range(8)]
    best = None
    for m in [mask] if mask is not None else range(8):
        grid = Grid(version)
        positions = grid.data_positions()
        padded = bits + [0] * (len(positions) - len(bits))  # remainder bits
        for (r, c), bit in zip(positions, padded):
            grid.dark[r][c] = bool(bit) ^ MASKS[m](r, c)
        grid.draw_format(format_bits(level, m))
        score = penalty(grid.dark)
        if best is None or score < best[0]:
            best = (score, m, grid)
    _, m, grid = best
    return Symbol(version, level, m, grid.dark, blocks)


# ---------- decoding from a grid of modules ----------

@dataclass
class Reading:
    text: bytes
    version: int
    level: str
    mask: int
    format_errors: int
    block_errors: list[int]  # symbols corrected in each RS block
    block_capacity: int  # errors each block could have absorbed
    erasures: list[int]
    data_codewords: list[int] = field(default_factory=list)


@dataclass
class BlockReport:
    """What happened to one Reed–Solomon block of a symbol."""
    data_size: int
    ec: int
    ok: bool
    errors: list[int]  # positions within the block that were wrong and got corrected
    erasures: list[int]  # positions flagged as unreadable and filled in
    modules: list[list[tuple[int, int]]]  # each codeword's eight module positions, in block order
    problem: str = ""


@dataclass
class Inspection:
    version: int
    level: str
    mask: int
    format_errors: int
    blocks: list[BlockReport]
    data: list[int] | None  # corrected data codewords, if every block decoded


def inspect_modules(modules: list[list[bool]], unsure: list[list[bool]] | None = None) -> Inspection:
    """Run every block of a symbol through the Reed–Solomon decoder and report each one, even when some fail.

    `unsure` marks modules the reader couldn't see clearly; a codeword containing one becomes an erasure,
    which costs the decoder half as much as an error."""
    n = len(modules)
    if (n - 17) % 4 or not 1 <= (n - 17) // 4 <= MAX_VERSION:
        raise QRError(f"a {n}×{n} grid is not a supported QR size")
    version = (n - 17) // 4
    if version >= 7:
        # The size already says which version this is; the BCH-protected copy is checked for consistency.
        word = 0
        for i in range(18):
            word |= modules[i // 3][n - 11 + i % 3] << i
        found, dist = nearest(word, VERSION_CODEWORDS)
        if dist <= 3 and found != version:
            raise QRError("version information disagrees with the symbol's size")
    level, mask, ferr = read_format(modules)
    positions = Grid(version).data_positions()
    ec, sizes = block_layout(version, level)
    total = sum(sizes) + ec * len(sizes)

    # Interleaved codeword k belongs to block owner[k]; undo the column-by-column order used when writing.
    owner = [j for i in range(max(sizes)) for j, size in enumerate(sizes) if i < size]
    owner += [j for _ in range(ec) for j in range(len(sizes))]
    words = [[] for _ in sizes]
    flags = [[] for _ in sizes]
    places = [[] for _ in sizes]
    for k, j in enumerate(owner):
        cells = positions[8 * k:8 * k + 8]
        bits = [modules[r][c] ^ MASKS[mask](r, c) for r, c in cells]
        words[j].append(int("".join("1" if b else "0" for b in bits), 2))
        flags[j].append(bool(unsure) and any(unsure[r][c] for r, c in cells))
        places[j].append(cells)

    reports, data = [], []
    for j, (block, flag) in enumerate(zip(words, flags)):
        erasures = [i for i, f in enumerate(flag) if f]
        if len(erasures) > ec:
            erasures = []  # too much doubt to use; fall back to plain error correction
        try:
            try:
                out = rs.decode(block, ec, erasures=erasures)
            except rs.DecodeError:
                if not erasures:
                    raise
                out = rs.decode(block, ec)  # the erasure hints may have been wrong
            reports.append(BlockReport(sizes[j], ec, True, out.errors, out.erasures, places[j]))
            data.extend(out.message)
        except rs.DecodeError as err:
            reports.append(BlockReport(sizes[j], ec, False, [], erasures, places[j], str(err)))
    ok = all(b.ok for b in reports)
    return Inspection(version, level, mask, ferr, reports, data if ok else None)


def decode_modules(modules: list[list[bool]], unsure: list[list[bool]] | None = None) -> Reading:
    """Read a QR symbol from its module grid, or raise QRError if any block can't be corrected."""
    found = inspect_modules(modules, unsure)
    if found.data is None:
        bad = sum(not b.ok for b in found.blocks)
        raise QRError(f"{bad} of {len(found.blocks)} blocks had more damage than their check symbols can repair")
    blocks = found.blocks
    return Reading(_parse(found.data, found.version), found.version, found.level, found.mask, found.format_errors,
                   [len(b.errors) + len(b.erasures) for b in blocks], blocks[0].ec // 2,
                   [len(b.erasures) for b in blocks], found.data)


ALNUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:"


def _parse(codewords: list[int], version: int) -> bytes:
    """Numeric, alphanumeric and byte segments, so codes made by other software can be read too."""
    bits = "".join(f"{b:08b}" for b in codewords)
    pos, out = 0, bytearray()

    def take(k: int) -> int:
        nonlocal pos
        if pos + k > len(bits):
            raise QRError("data ran out in the middle of a segment")
        v = int(bits[pos:pos + k], 2)
        pos += k
        return v

    while pos + 4 <= len(bits):
        mode = take(4)
        if mode == 0:
            break
        if mode == 0b0100:
            count = take(8 if version <= 9 else 16)
            out.extend(take(8) for _ in range(count))
        elif mode == 0b0001:
            count = take(10 if version <= 9 else 12)
            for _ in range(count // 3):
                out.extend(f"{take(10):03d}".encode())
            if count % 3 == 2:
                out.extend(f"{take(7):02d}".encode())
            elif count % 3 == 1:
                out.extend(f"{take(4):01d}".encode())
        elif mode == 0b0010:
            count = take(9 if version <= 9 else 11)
            for _ in range(count // 2):
                v = take(11)
                out.extend((ALNUM[v // 45] + ALNUM[v % 45]).encode())
            if count % 2:
                out.extend(ALNUM[take(6)].encode())
        elif mode == 0b0111:  # ECI designator: skip the assignment number
            take(8)
        else:
            raise QRError(f"unsupported segment mode {mode:04b}")
    return bytes(out)

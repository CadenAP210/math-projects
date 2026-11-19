"""Just enough strict DER to read ECDSA signatures and EC public keys.

Strictness matters: a parser that accepts several encodings of one signature makes signatures malleable,
which is how Bitcoin transaction IDs could be altered before BIP 66.
"""

from __future__ import annotations


class DerError(ValueError):
    pass


def _read_tlv(data: bytes, pos: int) -> tuple[int, bytes, int]:
    if pos + 2 > len(data):
        raise DerError("truncated")
    tag, first = data[pos], data[pos + 1]
    pos += 2
    if first < 0x80:
        length = first
    else:
        count = first & 0x7F
        if count == 0 or count > 4 or pos + count > len(data):
            raise DerError("bad length")
        if data[pos] == 0:
            raise DerError("length has a leading zero")
        length = int.from_bytes(data[pos:pos + count], "big")
        if length < 0x80:
            raise DerError("long-form length for a short value")
        pos += count
    if pos + length > len(data):
        raise DerError("truncated")
    return tag, data[pos:pos + length], pos + length


def _read_all(data: bytes) -> list[tuple[int, bytes]]:
    out, pos = [], 0
    while pos < len(data):
        tag, value, pos = _read_tlv(data, pos)
        out.append((tag, value))
    return out


def _single(data: bytes, tag: int) -> bytes:
    t, value, end = _read_tlv(data, 0)
    if t != tag or end != len(data):
        raise DerError("unexpected structure")
    return value


def _length(n: int) -> bytes:
    if n < 0x80:
        return bytes([n])
    body = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(body)]) + body


def _integer(v: int) -> bytes:
    body = v.to_bytes(v.bit_length() // 8 + 1, "big")  # one spare byte keeps the sign bit clear
    while len(body) > 1 and body[0] == 0 and body[1] < 0x80:
        body = body[1:]
    return b"\x02" + _length(len(body)) + body


def encode_signature(r: int, s: int) -> bytes:
    body = _integer(r) + _integer(s)
    return b"\x30" + _length(len(body)) + body


def _parse_integer(body: bytes) -> int:
    if not body:
        raise DerError("empty integer")
    if body[0] & 0x80:
        raise DerError("negative integer")
    if len(body) > 1 and body[0] == 0 and body[1] < 0x80:
        raise DerError("integer has a superfluous leading zero")
    return int.from_bytes(body, "big")


def decode_signature(data: bytes) -> tuple[int, int]:
    parts = _read_all(_single(data, 0x30))
    if len(parts) != 2 or any(tag != 0x02 for tag, _ in parts):
        raise DerError("a signature is SEQUENCE { INTEGER r, INTEGER s }")
    return _parse_integer(parts[0][1]), _parse_integer(parts[1][1])


OID_EC_PUBLIC_KEY = bytes.fromhex("2a8648ce3d0201")
CURVE_OIDS = {"P-256": bytes.fromhex("2a8648ce3d030107"), "secp256k1": bytes.fromhex("2b8104000a")}


def decode_public_key_info(data: bytes, curve_name: str) -> bytes:
    """The SEC 1 point inside a SubjectPublicKeyInfo, if it names the expected curve."""
    parts = _read_all(_single(data, 0x30))
    if len(parts) != 2 or parts[0][0] != 0x30 or parts[1][0] != 0x03:
        raise DerError("not a SubjectPublicKeyInfo")
    algorithm = _read_all(parts[0][1])
    if len(algorithm) != 2 or algorithm[0] != (0x06, OID_EC_PUBLIC_KEY):
        raise DerError("not an EC public key")
    if algorithm[1] != (0x06, CURVE_OIDS[curve_name]):
        raise DerError("wrong or explicitly specified curve")
    bits = parts[1][1]
    if not bits or bits[0] != 0:
        raise DerError("public key bit string has unused bits")
    return bits[1:]

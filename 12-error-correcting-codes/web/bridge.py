"""JSON endpoints the web page calls through the shared Pyodide worker."""

from __future__ import annotations

import base64
import json
import time

import numpy as np

from codes import channel, ldpc, polar, qr, reader, rs, synth

_ldpc: ldpc.LDPC | None = None
_polar: polar.Polar | None = None


def _rows(grid) -> list[str]:
    return ["".join("1" if x else "0" for x in row) for row in grid]


def _grid(rows: list[str]) -> list[list[bool]]:
    return [[c == "1" for c in row] for row in rows]


def _text(data: bytes) -> str:
    return data.decode("utf-8", "replace")


def make(text: str, level: str) -> dict:
    sym = qr.encode(text, level)
    ec, sizes = qr.block_layout(sym.version, level)
    return {"rows": _rows(sym.modules), "version": sym.version, "level": level, "mask": sym.mask,
            "blocks": len(sizes), "ec": ec, "data": sum(sizes), "capacity": qr.data_capacity(sym.version, level)}


def inspect(rows: list[str], unsure: list[str] | None = None) -> dict:
    """Decode a (possibly damaged) symbol and report every block, for drawing corrections on the code."""
    try:
        found = qr.inspect_modules(_grid(rows), _grid(unsure) if unsure else None)
    except qr.QRError as err:
        return {"ok": False, "problem": str(err), "blocks": []}
    out = {"ok": found.data is not None, "version": found.version, "level": found.level, "mask": found.mask,
           "format_errors": found.format_errors,
           "blocks": [{"ok": b.ok, "data": b.data_size, "ec": b.ec, "errors": b.errors, "erasures": b.erasures,
                       "cells": b.modules, "problem": b.problem} for b in found.blocks]}
    if found.data is not None:
        try:
            out["text"] = _text(qr._parse(found.data, found.version))
        except qr.QRError as err:  # every block decoded, but to the wrong codeword
            out.update(ok=False, problem=f"the corrected data doesn't parse: {err}")
    else:
        bad = sum(not b.ok for b in found.blocks)
        out["problem"] = f"{bad} of {len(found.blocks)} blocks had more damage than their check symbols can repair"
    return out


def photo(ink: list[list[float]], angle: float, tilt: float, light: float, blur: float, noise: float,
          seed: int, size: int = 480) -> dict:
    """A simulated photograph of the module grid, ink amounts in [0, 1] so smudges photograph grey."""
    rng = np.random.default_rng(seed)
    corners = synth.corners_for(rng, size, angle, tilt)
    img = synth.photograph(ink, corners, out=size, blur=blur, noise=noise, light=light, rng=rng)
    return {"w": size, "h": size, "pixels": base64.b64encode(img.astype(np.uint8).tobytes()).decode(),
            "corners": corners.tolist()}


def read_photo(pixels: str, w: int, h: int) -> dict:
    gray = np.frombuffer(base64.b64decode(pixels), np.uint8).reshape(h, w).astype(np.float32)
    t0 = time.perf_counter()
    try:
        result, loc = reader.read(gray)
    except reader.NotFound as err:
        return {"ok": False, "problem": str(err), "ms": (time.perf_counter() - t0) * 1000}
    return {"ok": True, "text": _text(result.text), "version": result.version, "level": result.level,
            "corners": loc.corners, "finders": loc.finders, "fit": loc.fit,
            "corrected": result.block_errors, "erased": result.erasures, "capacity": result.block_capacity,
            "ms": (time.perf_counter() - t0) * 1000}


def rs_trace(message: str, nsym: int, received: list[int], erasures: list[int]) -> dict:
    """Every intermediate quantity of one Reed–Solomon decode, for the step-by-step panel."""
    msg = list(message.encode("latin-1", "replace"))
    word = rs.encode(msg, nsym)
    n = len(word)
    work = list(received)
    for i in erasures:
        work[i] = 0
    S = rs.syndromes(work, nsym)
    out = {"codeword": word, "syndromes": S, "n": n, "nsym": nsym}
    try:
        d = rs.decode(received, nsym, erasures=erasures)
    except rs.DecodeError as err:
        return {**out, "ok": False, "problem": str(err)}
    fixed = rs.encode(d.message, nsym)
    positions = sorted(set(d.errors) | set(d.erasures))
    return {**out, "ok": True, "locator": d.locator, "positions": positions, "errors": d.errors,
            "erasures": d.erasures, "magnitudes": [received[i] ^ fixed[i] for i in positions],
            "corrected": fixed, "message": _text(bytes(d.message)), "matches": d.message == msg}


def _codes():
    global _ldpc, _polar
    if _ldpc is None:
        _ldpc = ldpc.make(1008, seed=0)
        _polar = polar.make(1024, 512, design_snr_db=2.5)
    return _ldpc, _polar


def transmit(bits: str, scheme: str, ebn0: float, seed: int) -> dict:
    """Send a bit string at the given Eb/N0 with no code, the LDPC code or the polar code; return what
    comes out after decoding, with the same energy spent per information bit in every case."""
    rng = np.random.default_rng(seed)
    data = np.frombuffer(bits.encode(), np.uint8) - ord("0")
    t0 = time.perf_counter()
    if scheme == "uncoded":
        out = (ldpc.bpsk_awgn(data[None, :], ebn0, 1.0, rng)[0] < 0).astype(np.uint8)
        raw = int((out != data).sum())
    else:
        L, P = _codes()
        k = L.k if scheme == "ldpc" else P.K
        frames = -(-len(data) // k)
        msg = np.zeros((frames, k), np.uint8)
        msg.ravel()[: len(data)] = data
        if scheme == "ldpc":
            cw = ldpc.encode(L, msg)
            llr = ldpc.bpsk_awgn(cw, ebn0, L.rate, rng)
            hard, _ = ldpc.decode(L, llr)
            got = hard[:, L.info]
        else:
            cw = polar.encode(P, msg)
            llr = ldpc.bpsk_awgn(cw, ebn0, P.rate, rng)
            got = polar.decode(P, llr)
        raw = int(((llr < 0) != cw).sum())
        out = got.ravel()[: len(data)]
    return {"bits": "".join(map(str, out.tolist())), "errors": int((out != data).sum()), "flipped": raw,
            "ms": (time.perf_counter() - t0) * 1000}


def ber_point(scheme: str, ebn0: float, frames: int, seed: int) -> dict:
    """One batch of a bit-error-rate measurement, for spreading a curve over several workers."""
    L, P = _codes()
    rng = np.random.default_rng(seed)
    if scheme == "ldpc":
        msg = rng.integers(0, 2, (frames, L.k))
        hard, _ = ldpc.decode(L, ldpc.bpsk_awgn(ldpc.encode(L, msg), ebn0, L.rate, rng))
        wrong = hard[:, L.info] != msg
    else:
        msg = rng.integers(0, 2, (frames, P.K)).astype(np.uint8)
        wrong = polar.decode(P, ldpc.bpsk_awgn(polar.encode(P, msg), ebn0, P.rate, rng)) != msg
    return {"errors": int(wrong.sum()), "bits": int(msg.size), "bad_frames": int(wrong.any(1).sum())}


def limits() -> dict:
    return {"shannon_half": channel.shannon_limit_db(0.5), "bpsk_half": channel.bpsk_limit_db(0.5)}


def warm() -> dict:
    """Build the LDPC and polar codes ahead of first use."""
    t0 = time.perf_counter()
    _codes()
    return {"ms": (time.perf_counter() - t0) * 1000}


ENDPOINTS = {"make": make, "inspect": inspect, "photo": photo, "read_photo": read_photo, "rs_trace": rs_trace,
             "transmit": transmit, "ber_point": ber_point, "limits": limits, "warm": warm}


def dispatch(fn: str, args_json: str) -> str:
    return json.dumps(ENDPOINTS[fn](**json.loads(args_json)))

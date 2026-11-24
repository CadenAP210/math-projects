"""Write ML-KEM test vectors produced by OpenSSL (3.5 or later), independent of this package.

For each parameter set and seed: OpenSSL derives the key pair from the 64-byte seed d‖z, encapsulates with a
fixed message (hexikme), and decapsulates a tampered ciphertext (implicit rejection). The test suite then checks
lattice.kyber against these bytes. Run:  python scripts/make_vectors.py [path-to-openssl]
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

OPENSSL = sys.argv[1] if len(sys.argv) > 1 else "/opt/homebrew/bin/openssl"
SIZES = {"ML-KEM-512": 800, "ML-KEM-768": 1184, "ML-KEM-1024": 1568}


def run(*args):
    subprocess.run([OPENSSL, *args], check=True, capture_output=True)


def main():
    out = []
    rng = __import__("random").Random(203)
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        for name, ek_len in SIZES.items():
            for i in range(4):
                seed = bytes(rng.getrandbits(8) for _ in range(64))
                m = bytes(rng.getrandbits(8) for _ in range(32))
                run("genpkey", "-algorithm", name, "-pkeyopt", f"hexseed:{seed.hex()}", "-out", str(t / "k.pem"))
                run("pkey", "-in", str(t / "k.pem"), "-pubout", "-outform", "DER", "-out", str(t / "pub.der"))
                ek = (t / "pub.der").read_bytes()[-ek_len:]
                run("pkeyutl", "-encap", "-inkey", str(t / "k.pem"), "-pkeyopt", f"hexikme:{m.hex()}",
                    "-secret", str(t / "ss"), "-out", str(t / "ct"))
                ct = (t / "ct").read_bytes()
                bad = bytearray(ct)
                bad[rng.randrange(len(bad))] ^= 1 << rng.randrange(8)
                (t / "bad").write_bytes(bytes(bad))
                run("pkeyutl", "-decap", "-inkey", str(t / "k.pem"), "-in", str(t / "bad"), "-secret", str(t / "rej"))
                out.append({
                    "set": name, "seed": seed.hex(), "m": m.hex(),
                    "ek_sha3_256": hashlib.sha3_256(ek).hexdigest(),
                    "ct": ct.hex(), "ss": (t / "ss").read_bytes().hex(),
                    "tampered_ct": bytes(bad).hex(), "rejection_ss": (t / "rej").read_bytes().hex(),
                })
    version = subprocess.run([OPENSSL, "version"], capture_output=True, text=True).stdout.strip()
    path = Path(__file__).resolve().parent.parent / "tests" / "vectors" / "mlkem_openssl.json"
    path.write_text(json.dumps({"source": version, "vectors": out}, indent=1))
    print(f"wrote {len(out)} vectors from {version} to {path}")


if __name__ == "__main__":
    main()

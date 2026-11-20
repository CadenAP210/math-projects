"""Regenerate tests/vectors/segno_qr.json: QR symbols made by segno, an independent encoder.

Needs `pip install segno`. Each entry records the text, version, level, mask, segment mode and segno's
module matrix, so the tests can check our encoder bit for bit and our decoder on codes we didn't write.
"""

import json
import random
from pathlib import Path

import segno

rng = random.Random(12)
out = []
for version in range(1, 11):
    for level in "LMQH":
        for mode, alphabet in (("byte", "abcdefghijklmnopqrstuvwxyz0123456789 .:/"),
                               ("alphanumeric", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 $%*+-./:"),
                               ("numeric", "0123456789")):
            mask = rng.randrange(8)
            length = rng.randint(1, 12 + 6 * version)
            text = "".join(rng.choice(alphabet) for _ in range(length))
            try:
                code = segno.make(text, version=version, error=level, mask=mask, mode=mode,
                                  boost_error=False, micro=False)
            except segno.DataOverflowError:
                continue
            out.append({"text": text, "version": version, "level": level, "mask": mask, "mode": mode,
                        "rows": ["".join("1" if x else "0" for x in row) for row in code.matrix]})
path = Path(__file__).resolve().parent.parent / "tests" / "vectors" / "segno_qr.json"
path.write_text(json.dumps({"source": f"segno {segno.__version__}", "codes": out}, indent=0))
print(len(out), "symbols written to", path)

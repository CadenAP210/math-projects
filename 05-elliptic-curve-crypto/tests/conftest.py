import json
from pathlib import Path

VECTORS = Path(__file__).parent / "vectors"


def wycheproof(name):
    return json.loads((VECTORS / name).read_text())

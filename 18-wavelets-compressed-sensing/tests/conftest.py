import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def images():
    d = np.load(ROOT / "data" / "images.npz")
    return {k: d[k].astype(float) for k in d.files}

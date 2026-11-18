"""Download and parse MNIST from the IDX files, caching them under data/."""

from __future__ import annotations

import gzip
import shutil
import ssl
import urllib.request
from pathlib import Path

import numpy as np

MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_mnist(dtype=np.float32) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (x_train, y_train, x_test, y_test); images are flattened to 784 and scaled to [0, 1]."""
    DATA_DIR.mkdir(exist_ok=True)
    arrays = {}
    for key, name in FILES.items():
        path = DATA_DIR / name
        if not path.exists():
            _download(MIRROR + name, path)
        arrays[key] = _parse_idx(path)
    x_train = arrays["train_images"].reshape(-1, 784).astype(dtype) / 255.0
    x_test = arrays["test_images"].reshape(-1, 784).astype(dtype) / 255.0
    return x_train, arrays["train_labels"].astype(np.int64), x_test, arrays["test_labels"].astype(np.int64)


def _download(url: str, path: Path) -> None:
    print(f"downloading {path.name}")
    # python.org builds on macOS ship without system root certificates; certifi fills the gap.
    try:
        import certifi

        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = ssl.create_default_context()
    partial = path.with_suffix(".part")
    with urllib.request.urlopen(url, context=context) as response, open(partial, "wb") as f:
        shutil.copyfileobj(response, f)
    partial.rename(path)


def _parse_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        raw = f.read()
    # IDX header: two zero bytes, a type code, the number of dimensions, then big-endian int32 sizes.
    ndim = raw[3]
    dims = np.frombuffer(raw, dtype=">i4", count=ndim, offset=4)
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)

"""Build data/terrain.npz: a 256 × 256 elevation grid around the summit of Mount St. Helens.

The source is the public Terrain Tiles dataset on AWS (Tilezen/Mapzen "terrarium" encoding: elevation in metres
= R·256 + G + B/256 − 32768), zoom 13. In the United States the tiles come from USGS 3DEP. Nine tiles are
mosaicked, a 512 × 512 square centred on the summit is cut out and averaged down to 256 × 256.

    python3 scripts/prepare_data.py            # downloads the tiles into a temporary folder
    python3 scripts/prepare_data.py TILEDIR    # or uses tiles already saved as t13_{x}_{y}.png
"""

from __future__ import annotations

import io
import math
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
Z = 13
SUMMIT = (46.1912, -122.1944)  # latitude, longitude
CROP = 512


def tile_coords(lat: float, lon: float, z: int) -> tuple[float, float]:
    n = 2**z
    x = (lon + 180) / 360 * n
    y = (1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def load_tile(x: int, y: int, folder: Path) -> np.ndarray:
    path = folder / f"t{Z}_{x}_{y}.png"
    if path.exists():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(URL.format(z=Z, x=x, y=y), timeout=30) as r:
            data = r.read()
        path.write_bytes(data)
    rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB")).astype(float)
    return rgb[..., 0] * 256 + rgb[..., 1] + rgb[..., 2] / 256 - 32768


def main(folder: Path):
    fx, fy = tile_coords(*SUMMIT, Z)
    cx, cy = int(fx * 256), int(fy * 256)  # summit in global pixels
    x0, y0 = (cx - CROP // 2) // 256, (cy - CROP // 2) // 256
    x1, y1 = (cx + CROP // 2) // 256, (cy + CROP // 2) // 256
    rows = []
    for ty in range(y0, y1 + 1):
        rows.append(np.hstack([load_tile(tx, ty, folder) for tx in range(x0, x1 + 1)]))
    mosaic = np.vstack(rows)
    ox, oy = cx - CROP // 2 - x0 * 256, cy - CROP // 2 - y0 * 256
    crop = mosaic[oy:oy + CROP, ox:ox + CROP]
    elev = crop.reshape(256, 2, 256, 2).mean(axis=(1, 3))
    # Ground size of one output pixel: the Web Mercator pixel at this zoom, shrunk by cos(latitude), doubled.
    metres = 2 * 40075016.686 / (256 * 2**Z) * math.cos(math.radians(SUMMIT[0]))
    np.savez_compressed(
        ROOT / "data" / "terrain.npz",
        elevation=elev.astype(np.float32),
        metres_per_pixel=np.float64(metres),
        summit=np.array(SUMMIT),
    )
    print(f"elevation {elev.min():.0f}–{elev.max():.0f} m, {metres:.1f} m per pixel, "
          f"{256 * metres / 1000:.2f} km across")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(Path(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory() as d:
            main(Path(d))

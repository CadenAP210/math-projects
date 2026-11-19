"""From linear radiance to a viewable image: exposure, a gentle highlight roll-off, then the sRGB curve."""

from __future__ import annotations

import numpy as np


def tonemap(radiance, exposure: float = 1.0):
    """Reinhard on luminance keeps hues while pulling the light's glare into range; then encode as sRGB."""
    x = np.asarray(radiance, dtype=float) * exposure
    lum = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
    scale = np.where(lum > 0, (lum / (1 + lum / 16)) / np.where(lum > 0, lum, 1), 1.0)
    return srgb(np.clip(x * scale[..., None], 0, 1))


def srgb(linear):
    linear = np.clip(linear, 0, 1)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * np.power(linear, 1 / 2.4) - 0.055)


def to_bytes(radiance, exposure: float = 1.0):
    return (tonemap(radiance, exposure) * 255 + 0.5).astype(np.uint8)

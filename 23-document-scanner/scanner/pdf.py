"""A minimal PDF writer: one scanned image per page, compressed with zlib (FlateDecode).

Black-and-white pages are stored at 1 bit per pixel, so a 150 dpi letter page is about 30 kB. Greyscale and
colour pages are 8 bits per channel. The file follows the PDF 1.4 structure: numbered objects, a cross-reference
table giving each object's byte offset, and a trailer pointing at the catalogue.
"""

from __future__ import annotations

import zlib

import numpy as np

POINTS_PER_INCH = 72.0


def _image_stream(img: np.ndarray) -> tuple[bytes, str, int]:
    img = np.asarray(img)
    if img.ndim == 3:
        data = np.clip(np.round(img), 0, 255).astype(np.uint8).tobytes()
        return zlib.compress(data, 9), "/DeviceRGB", 8
    u8 = np.clip(np.round(img), 0, 255).astype(np.uint8)
    if np.isin(u8, (0, 255)).all():
        # 1 bit per pixel, rows padded to whole bytes; in DeviceGray a 1 bit is white.
        bits = np.packbits(u8 > 127, axis=1)
        return zlib.compress(bits.tobytes(), 9), "/DeviceGray", 1
    return zlib.compress(u8.tobytes(), 9), "/DeviceGray", 8


def write_pdf(pages: list[np.ndarray], dpi: float = 150.0, title: str = "Scan") -> bytes:
    """Build a PDF with each image filling one page sized from its pixel dimensions at `dpi`."""
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog = add(b"")  # filled in once the page tree exists
    pages_id = add(b"")
    kids = []
    for img in pages:
        h, w = np.asarray(img).shape[:2]
        stream, space, bpc = _image_stream(img)
        im_id = add(
            b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace %s /BitsPerComponent %d "
            b"/Filter /FlateDecode /Length %d >>\nstream\n" % (w, h, space.encode(), bpc, len(stream))
            + stream
            + b"\nendstream"
        )
        pw, ph = w / dpi * POINTS_PER_INCH, h / dpi * POINTS_PER_INCH
        content = b"q %.2f 0 0 %.2f 0 0 cm /Im0 Do Q" % (pw, ph)
        c_id = add(b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")
        page_id = add(
            b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 %.2f %.2f] /Resources << /XObject << /Im0 %d 0 R >> >> "
            b"/Contents %d 0 R >>" % (pages_id, pw, ph, im_id, c_id)
        )
        kids.append(page_id)
    objects[catalog - 1] = b"<< /Type /Catalog /Pages %d 0 R >>" % pages_id
    objects[pages_id - 1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (
        b" ".join(b"%d 0 R" % k for k in kids),
        len(kids),
    )
    safe = title.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)").encode("latin-1", "replace")
    info = add(b"<< /Title (%s) /Producer (scanner, NumPy) >>" % safe)

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root %d 0 R /Info %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        catalog,
        info,
        xref,
    )
    return bytes(out)

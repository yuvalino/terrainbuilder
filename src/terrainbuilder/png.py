"""Minimal PNG codec on numpy arrays (standard library ``zlib`` only).

:func:`read_png` decodes non-interlaced PNGs of bit depth 1-8 (greyscale, greyscale + alpha,
RGB, RGBA, palette) into ``(H, W, C)`` ``uint8`` arrays.

:func:`encode_png` / :func:`write_png` produce 8-bit RGB or RGBA files with one fixed layout,
the one Terrain Builder's tile files have:

* chunks ``IHDR``, ``sBIT`` (8 for every channel), ``IDAT`` in pieces of 8192 bytes, ``IEND``;
* per row the filter (0..4, tried in that order) with the smallest sum of
  ``min(b, 256 - b)`` over the filtered bytes, the first one on a tie;
* one zlib stream: level 6, window 15, memLevel 8, strategy ``Z_FILTERED``.

With these settings the 484 satellite tiles and 484 mask tiles of the Capraia sample are
reproduced byte for byte.
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

__all__ = ["PngError", "read_png", "decode_png", "encode_png", "write_png", "filter_rows"]

SIGNATURE = b"\x89PNG\r\n\x1a\n"
IDAT_SIZE = 8192

_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


class PngError(ValueError):
    pass


# --------------------------------------------------------------------------
# writer
# --------------------------------------------------------------------------

def filter_rows(img: np.ndarray) -> bytes:
    """Filtered scanlines (filter byte + data per row) of an ``(H, W, C)`` uint8 image.

    Every row gets the filter with the smallest sum of ``min(b, 256 - b)`` over its filtered
    bytes; on a tie the lowest filter number wins.
    """
    h, w, c = img.shape
    cur = img.reshape(h, w * c).astype(np.int16)
    up = np.zeros_like(cur)
    up[1:] = cur[:-1]
    left = np.zeros_like(cur)
    left[:, c:] = cur[:, :-c]
    ul = np.zeros_like(cur)
    ul[1:, c:] = cur[:-1, :-c]
    p = left + up - ul
    pa, pb, pc = np.abs(p - left), np.abs(p - up), np.abs(p - ul)
    paeth = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, up, ul))
    del p, pa, pb, pc
    cands = np.empty((5, h, w * c), dtype=np.uint8)
    cands[0] = cur
    cands[1] = (cur - left) & 255
    cands[2] = (cur - up) & 255
    cands[3] = (cur - ((left + up) >> 1)) & 255
    cands[4] = (cur - paeth) & 255
    # min(b, 256 - b) is the magnitude of the byte read as a signed number
    cost = np.abs(cands.view(np.int8).astype(np.int16)).sum(axis=2, dtype=np.int64)
    best = np.argmin(cost, axis=0)          # first minimum
    out = np.empty((h, 1 + w * c), dtype=np.uint8)
    out[:, 0] = best
    out[:, 1:] = cands[best, np.arange(h)]
    return out.tobytes()


def _chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))


def encode_png(img: np.ndarray) -> bytes:
    """PNG file bytes of an ``(H, W, 3)`` (RGB) or ``(H, W, 4)`` (RGBA) uint8 image."""
    img = np.asarray(img)
    if img.ndim != 3 or img.shape[2] not in (3, 4) or img.dtype != np.uint8:
        raise PngError("encode_png needs an (H, W, 3) or (H, W, 4) uint8 array")
    h, w, c = img.shape
    if h == 0 or w == 0:
        raise PngError("empty image")
    co = zlib.compressobj(6, zlib.DEFLATED, 15, 8, zlib.Z_FILTERED)
    data = co.compress(filter_rows(img)) + co.flush()
    out = [SIGNATURE,
           _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2 if c == 3 else 6, 0, 0, 0)),
           _chunk(b"sBIT", b"\x08" * c)]
    for i in range(0, len(data), IDAT_SIZE):
        out.append(_chunk(b"IDAT", data[i:i + IDAT_SIZE]))
    out.append(_chunk(b"IEND", b""))
    return b"".join(out)


def write_png(path, img: np.ndarray) -> None:
    Path(path).write_bytes(encode_png(img))


# --------------------------------------------------------------------------
# reader
# --------------------------------------------------------------------------

def _unfilter(raw: bytes, h: int, stride: int, bpp: int) -> np.ndarray:
    if len(raw) < h * (stride + 1):
        raise PngError("image data is too short")
    rows = np.frombuffer(raw, dtype=np.uint8, count=h * (stride + 1)).reshape(h, stride + 1)
    out = np.zeros((h, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.uint8)
    for y in range(h):
        ft = int(rows[y, 0])
        line = rows[y, 1:]
        if ft == 0:
            cur = line
        elif ft == 1:
            cur = line.copy()
            for k in range(bpp):
                cur[k::bpp] = np.cumsum(line[k::bpp], dtype=np.uint8)
        elif ft == 2:
            cur = line + prev
        elif ft in (3, 4):
            buf = bytearray(line.tobytes())
            pv = prev.tobytes()
            if ft == 3:
                for i in range(stride):
                    a = buf[i - bpp] if i >= bpp else 0
                    buf[i] = (buf[i] + ((a + pv[i]) >> 1)) & 255
            else:
                for i in range(stride):
                    if i >= bpp:
                        a, c = buf[i - bpp], pv[i - bpp]
                    else:
                        a = c = 0
                    b = pv[i]
                    p = a + b - c
                    da, db, dc = abs(p - a), abs(p - b), abs(p - c)
                    pr = a if (da <= db and da <= dc) else (b if db <= dc else c)
                    buf[i] = (buf[i] + pr) & 255
            cur = np.frombuffer(bytes(buf), dtype=np.uint8)
        else:
            raise PngError(f"bad filter type {ft} in row {y}")
        out[y] = cur
        prev = out[y]
    return out


def decode_png(data: bytes, *, expand_palette: bool = True) -> np.ndarray:
    """Decode PNG bytes to an ``(H, W, C)`` uint8 array.

    ``C`` is 1 (grey), 2 (grey + alpha), 3 (RGB) or 4 (RGBA).  Palette images become RGB,
    or RGBA when the file has a ``tRNS`` chunk; with ``expand_palette=False`` the palette
    indices are returned as ``(H, W, 1)``.  Sample values of bit depths below 8 are scaled to
    0..255 for greyscale.  Interlaced and 16-bit files are not supported.
    """
    if data[:8] != SIGNATURE:
        raise PngError("not a PNG file")
    pos = 8
    header = None
    palette = None
    trns = None
    idat = []
    while pos + 8 <= len(data):
        length, tag = struct.unpack_from(">I4s", data, pos)
        body = data[pos + 8:pos + 8 + length]
        if len(body) != length:
            raise PngError("truncated chunk")
        pos += 12 + length
        if tag == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif tag == b"PLTE":
            palette = np.frombuffer(body, dtype=np.uint8).reshape(-1, 3)
        elif tag == b"tRNS":
            trns = body
        elif tag == b"IDAT":
            idat.append(body)
        elif tag == b"IEND":
            break
    if header is None:
        raise PngError("no IHDR chunk")
    w, h, depth, ctype, _comp, _filt, interlace = header
    if ctype not in _CHANNELS:
        raise PngError(f"bad colour type {ctype}")
    if interlace:
        raise PngError("interlaced PNG files are not supported")
    if depth > 8 or (depth < 8 and ctype not in (0, 3)):
        raise PngError(f"bit depth {depth} is not supported for colour type {ctype}")
    ch = _CHANNELS[ctype]
    stride = (w * ch * depth + 7) // 8
    bpp = max(1, ch * depth // 8)
    try:
        raw = zlib.decompress(b"".join(idat))
    except zlib.error as e:
        raise PngError(f"bad image data: {e}") from None
    px = _unfilter(raw, h, stride, bpp)
    if depth < 8:
        bits = np.unpackbits(px, axis=1)[:, :w * depth].reshape(h, w, depth)
        px = np.zeros((h, w), dtype=np.uint8)
        for k in range(depth):
            px = (px << 1) | bits[:, :, k]
        if ctype == 0:
            px = (px.astype(np.uint16) * 255 // ((1 << depth) - 1)).astype(np.uint8)
    img = px.reshape(h, w, ch)
    if ctype == 3 and expand_palette:
        if palette is None:
            raise PngError("palette image without a PLTE chunk")
        idx = img[:, :, 0]
        if int(idx.max(initial=0)) >= len(palette):
            raise PngError("palette index out of range")
        rgb = palette[idx]
        if trns is not None:
            alpha = np.full(len(palette), 255, dtype=np.uint8)
            alpha[:len(trns)] = np.frombuffer(trns, dtype=np.uint8)[:len(palette)]
            rgb = np.dstack([rgb, alpha[idx]])
        img = rgb
    return np.ascontiguousarray(img)


def read_png(path, *, expand_palette: bool = True) -> np.ndarray:
    """Read a PNG file, see :func:`decode_png`."""
    return decode_png(Path(path).read_bytes(), expand_palette=expand_palette)

"""The editable world file (``8WVR`` / ``1WZD``): writing it from arrays and reading it back.

Layout: magic, material grid size (x, y), terrain grid size (x, y), material cell size in metres
(float32); heights (float32, row 0 = south); material grid (uint16); material names; object
records; a closing record.  An object record is a 4x3 float32 matrix (rows aside, up, dir,
position), an id, the length of the model name, in ``1WZD`` one more dword, and the name.
"""
from __future__ import annotations

import struct

import numpy as np

__all__ = ["OBJECT_DTYPE", "WrpError", "TERMINATOR_FILL", "write_8wvr", "read_8wvr"]

#: One placed object.  ``transform`` holds the rows ``[aside, up, dir, position]``
#: (world = aside*x + up*y + dir*z + position); world axes: x = east, y = up, z = north.
OBJECT_DTYPE = np.dtype([
    ("model", "<i4"),
    ("id", "<i4"),
    ("transform", "<f4", (4, 3)),
])


class WrpError(ValueError):
    pass


_EDITABLE_MAGICS = (b"8WVR", b"1WZD")


#: The 12 transform dwords of the closing record as Terrain Builder writes them.
TERMINATOR_FILL = 0x7FC87F88


def _name_bytes(name) -> bytes:
    return bytes(name) if isinstance(name, (bytes, bytearray, memoryview)) else str(name).encode("utf-8")


def _u32_column(values, n: int) -> np.ndarray:
    """``values`` (scalar or one per row, signed or unsigned 32 bit) as an (n, 4) byte block."""
    a = np.asarray(values)
    if a.dtype.kind != "u":
        a = a.astype(np.int64) & 0xFFFFFFFF
    a = np.ascontiguousarray(np.broadcast_to(a.astype("<u4"), (n,)))
    return a.view(np.uint8).reshape(n, 4)


def write_8wvr(path_or_file, *, heights, material_index, materials, objects, texture_cell_size,
               magic: bytes = b"1WZD", models=None, object_extra=0,
               terminator_pad: bytes = b"\0\0\0\0", terminator: bytes | None = None) -> int:
    """Write the editable layout (``8WVR`` or ``1WZD``) from plain arrays; returns the byte count.

    ``heights`` (rows x columns, float32) and ``material_index`` (uint16) have row 0 = south, as
    everywhere in this package.  ``materials`` is the list :func:`read_8wvr` returns: one name
    per index, index 0 normally empty; ``str`` (written as UTF-8) or ``bytes``.

    ``objects`` is an array with the fields ``model``, ``id`` and ``transform`` of
    :data:`OBJECT_DTYPE` (rows aside, up, dir, position); ``models`` gives the name for each
    ``model`` index.  Records are written in array order.  An object whose name is empty is not
    written (a zero length would close the list).

    ``1WZD`` only: ``object_extra`` is the dword between the name length and the name, one value
    for all objects or one per object.  Terrain Builder sets its low byte from the object and
    leaves the other three undefined; the default is 0.

    The closing record is 12 dwords :data:`TERMINATOR_FILL`, the 4 bytes ``terminator_pad``
    (they vary in Terrain Builder's output; default 0) and a zero length.  ``terminator``
    replaces the whole record (``"terminator"`` of a file that was read).

    A file read with :func:`read_8wvr` as ``w`` is reproduced by ``write_8wvr(p,
    heights=w["heights"], material_index=w["material_index"], materials=w["materials"],
    objects=w["objects"], models=w["models"], texture_cell_size=w["texture_cell_size"],
    magic=w["format"].encode(), object_extra=w["object_extra"], terminator=w["terminator"])``.
    """
    magic = bytes(magic)
    if magic not in _EDITABLE_MAGICS:
        raise WrpError(f"unsupported magic {magic!r}")
    heights = np.asarray(heights)
    material_index = np.asarray(material_index)
    if heights.ndim != 2 or material_index.ndim != 2:
        raise WrpError("heights and material_index must be 2-D")
    ter_y, ter_x = heights.shape
    tex_y, tex_x = material_index.shape
    head = magic + struct.pack("<4I", tex_x, tex_y, ter_x, ter_y) + np.asarray(texture_cell_size, dtype="<f4").tobytes()
    mat = bytearray(struct.pack("<I", len(materials)))
    for m in materials:
        m = _name_bytes(m)
        if m:
            mat += struct.pack("<I", len(m)) + m
        mat += b"\0\0\0\0"

    if terminator is None:
        terminator_pad = bytes(terminator_pad)
        if len(terminator_pad) != 4:
            raise WrpError("terminator_pad must be 4 bytes")
        terminator = struct.pack("<12I", *([TERMINATOR_FILL] * 12)) + terminator_pad + b"\0\0\0\0"
    else:
        terminator = bytes(terminator)

    hdr = 60 if magic == b"1WZD" else 56
    body = b""
    n = 0 if objects is None else len(objects)
    if n:
        if models is None:
            raise WrpError("models is required when there are objects")
        names = [_name_bytes(m) for m in models]
        midx = np.asarray(objects["model"], dtype=np.int64)
        if midx.min() < 0 or midx.max() >= len(names):
            raise WrpError("object model index out of range")
        lens = np.fromiter((len(b) for b in names), dtype=np.int64, count=len(names))
        keep = lens[midx] > 0
        if not keep.all():
            objects, midx = objects[keep], midx[keep]
            if np.ndim(object_extra):
                object_extra = np.asarray(object_extra)[keep]
            n = len(objects)
    if n:
        ln = lens[midx]
        size = hdr + ln
        offs = np.concatenate(([0], np.cumsum(size)[:-1]))
        fixed = np.zeros((n, hdr), dtype=np.uint8)
        fixed[:, :48] = np.ascontiguousarray(objects["transform"], dtype="<f4").reshape(n, 12).view(np.uint8)
        fixed[:, 48:52] = _u32_column(objects["id"], n)
        fixed[:, 52:56] = _u32_column(ln, n)
        if hdr == 60:
            fixed[:, 56:60] = _u32_column(object_extra, n)
        out = np.empty(int(size.sum()), dtype=np.uint8)
        out[offs[:, None] + np.arange(hdr)[None, :]] = fixed
        # names: one scatter per distinct model
        order = np.argsort(midx, kind="stable")
        sorted_m = midx[order]
        starts = np.flatnonzero(np.concatenate(([True], sorted_m[1:] != sorted_m[:-1])))
        ends = np.concatenate((starts[1:], [n]))
        for a, b in zip(starts.tolist(), ends.tolist()):
            nm = np.frombuffer(names[int(sorted_m[a])], dtype=np.uint8)
            out[(offs[order[a:b]] + hdr)[:, None] + np.arange(nm.size)[None, :]] = nm
        body = out.tobytes()

    parts = (head, np.ascontiguousarray(heights, dtype="<f4").tobytes(),
             np.ascontiguousarray(material_index, dtype="<u2").tobytes(), bytes(mat), body, terminator)
    if hasattr(path_or_file, "write"):
        for p in parts:
            path_or_file.write(p)
    else:
        with open(path_or_file, "wb") as f:
            for p in parts:
                f.write(p)
    return sum(len(p) for p in parts)


def read_8wvr(source) -> dict:
    """Read an editable world file (a path or its bytes) back into plain values.

    Returns a dict with ``format``, ``heights``, ``material_index`` (both row 0 = south),
    ``materials``, ``texture_cell_size``, ``cell_size``, ``models`` (names), ``objects``
    (:data:`OBJECT_DTYPE`), ``object_extra`` (``1WZD``: the extra dword of every object) and
    ``terminator`` (the closing record's bytes).
    """
    data = source if isinstance(source, (bytes, bytearray, memoryview)) else open(source, "rb").read()
    data = bytes(data)
    magic = data[:4]
    if magic not in _EDITABLE_MAGICS:
        raise WrpError("not an 8WVR / 1WZD file")
    tex_x, tex_y, ter_x, ter_y = struct.unpack_from("<4I", data, 4)
    tex_cell = struct.unpack_from("<f", data, 20)[0]
    pos = 24
    heights = np.frombuffer(data, "<f4", ter_x * ter_y, pos).reshape(ter_y, ter_x).copy()
    pos += 4 * ter_x * ter_y
    index = np.frombuffer(data, "<u2", tex_x * tex_y, pos).reshape(tex_y, tex_x).copy()
    pos += 2 * tex_x * tex_y
    (count,) = struct.unpack_from("<I", data, pos)
    pos += 4
    materials = []
    for _ in range(count):
        name = ""
        while True:
            (ln,) = struct.unpack_from("<I", data, pos)
            pos += 4
            if ln == 0:
                break
            name = name or data[pos:pos + ln].split(b"\0", 1)[0].decode("utf-8", "replace")
            pos += ln
        materials.append(name)
    skip = 4 if magic == b"1WZD" else 0
    models: list[str] = []
    lookup: dict[bytes, int] = {}
    offsets, ids, midx = [], [], []
    tail = struct.Struct("<II").unpack_from
    end = len(data)
    while pos + 56 <= end:
        oid, ln = tail(data, pos + 48)
        if ln == 0:
            break
        name = data[pos + 56 + skip:pos + 56 + skip + ln]
        i = lookup.get(name)
        if i is None:
            i = lookup[name] = len(models)
            models.append(name.split(b"\0", 1)[0].decode("utf-8", "replace"))
        offsets.append(pos)
        ids.append(oid)
        midx.append(i)
        pos += 56 + skip + ln
    objects = np.zeros(len(offsets), dtype=OBJECT_DTYPE)
    extra = np.zeros(0, dtype="<u4")
    if offsets:
        offs = np.asarray(offsets, dtype=np.int64)
        raw = np.frombuffer(data, dtype=np.uint8)
        objects["transform"] = np.ascontiguousarray(raw[offs[:, None] + np.arange(48)[None, :]]).view("<f4").reshape(-1, 4, 3)
        objects["id"] = np.asarray(ids, dtype=np.uint32).astype(np.int32)
        objects["model"] = np.asarray(midx, dtype=np.int32)
        if skip:
            extra = np.ascontiguousarray(raw[offs[:, None] + np.arange(56, 60)[None, :]]).view("<u4").reshape(-1)
    return {"format": magic.decode("ascii"), "heights": heights, "material_index": index,
            "materials": materials, "texture_cell_size": tex_cell,
            "cell_size": tex_cell * tex_x / ter_x, "models": models, "objects": objects,
            "object_extra": extra, "terminator": data[pos:pos + 56], "trailing_bytes": end - pos}

"""Terrain Builder's WRP export: object matrices, positions, ids, names and the file itself.

The functions here turn the object records of a Terrain Builder project (as stored in its layer
files) into the values Terrain Builder writes into an exported ``1WZD`` / ``8WVR`` world, with
the same arithmetic, so that the bytes are equal.  

Conventions: ``heights`` and ``material_index`` have row 0 = south (as
everywhere in this package); project coordinates are easting / northing in
metres; the map frame's left / bottom edge is the world origin of the exported file.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .wrp import OBJECT_DTYPE, write_8wvr

__all__ = [
    "OBJECT_RECORD_DTYPE", "ExportTemplate", "normalize_angles", "object_matrices", "terrain_height",
    "object_centres", "object_positions", "object_ids", "object_extras", "object_name", "object_names",
    "export_wrp",
]

#: One object as a layer file stores it.  ``x``, ``y``: easting / northing of the model's
#: *origin*; angles in degrees; ``rel_height``: height of the origin above the terrain;
#: ``id``: the per-layer object id; ``template``: key of the object's template (an index into a
#: sequence of templates, or a key of a mapping such as the library's template hash).
OBJECT_RECORD_DTYPE = np.dtype([
    ("x", "<f8"), ("y", "<f8"),
    ("yaw", "<f4"), ("pitch", "<f4"), ("roll", "<f4"), ("scale", "<f4"), ("rel_height", "<f4"),
    ("id", "<u4"), ("flags", "<u4"),
    ("template", "<i4"),
])


@dataclass
class ExportTemplate:
    """What the export needs from a template library entry (``.tml`` ``<Template>``)."""
    name: str
    file: str
    bounding_center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    auto_center: bool = True
    scale: float = 1.0
    archive: str | None = None


_F32 = np.float32
_PI = _F32(3.1415927)
_180 = _F32(180.0)


# --------------------------------------------------------------------------
# templates
# --------------------------------------------------------------------------

def _lookup(templates, key: int):
    if isinstance(templates, Mapping):
        for k in (key, key & 0xFFFFFFFF, (key & 0xFFFFFFFF) - (1 << 32) if key & 0x80000000 else key):
            t = templates.get(k)
            if t is not None:
                return t
        return None
    return templates[key] if 0 <= key < len(templates) else None


def _resolve(records, templates):
    """Distinct templates used by ``records`` and, per record, the index into that list."""
    keys, inverse = np.unique(np.asarray(records["template"]), return_inverse=True)
    return [_lookup(templates, int(k)) for k in keys], inverse.reshape(-1)


def _template_columns(records, templates):
    """Per record: template scale (float32), bounding centre if auto-centred else 0 (float32 N x 3),
    and whether the template was found."""
    used, inverse = _resolve(records, templates)
    scale = np.ones(len(used), dtype=_F32)
    centre = np.zeros((len(used), 3), dtype=_F32)
    found = np.zeros(len(used), dtype=bool)
    for i, t in enumerate(used):
        if t is None:
            continue
        found[i] = True
        scale[i] = t.scale
        if t.auto_center and t.bounding_center is not None:
            centre[i] = t.bounding_center
    return scale[inverse], centre[inverse], found[inverse]


# --------------------------------------------------------------------------
# matrices
# --------------------------------------------------------------------------

def normalize_angles(angles) -> np.ndarray:
    """Angles as Terrain Builder holds them: 360 is subtracted while the value is above 360 and
    added while it is below 0, in single precision."""
    a = np.array(angles, dtype=_F32, copy=True)
    full = _F32(360.0)
    for _ in range(1 << 16):
        m = a > full
        if not m.any():
            break
        b = a[m] - full
        if np.array_equal(b, a[m]):
            break
        a[m] = b
    for _ in range(1 << 16):
        m = a < 0
        if not m.any():
            break
        b = a[m] + full
        if np.array_equal(b, a[m]):
            break
        a[m] = b
    return a


def _sin_cos(deg):
    rad = ((deg * _PI) / _180).astype(np.float64)       # single-precision radians
    return np.sin(rad).astype(_F32), np.cos(rad).astype(_F32)


def _mul(a, m):
    """``a * m`` for lists of 9 float32 columns (row-major), every element as
    ``(a[i][0]*m[0][j] + a[i][1]*m[1][j]) + a[i][2]*m[2][j]``."""
    return [(a[3 * i] * m[j] + a[3 * i + 1] * m[3 + j]) + a[3 * i + 2] * m[6 + j]
            for i in range(3) for j in range(3)]


def _matrix_columns(yaw, pitch, roll, k):
    n = yaw.shape[0]
    zero, one = np.zeros(n, dtype=_F32), np.ones(n, dtype=_F32)
    m = [k, zero, zero, zero, k, zero, zero, zero, k]
    s, c = _sin_cos(yaw)
    m = _mul([c, zero, s, zero, one, zero, -s, zero, c], m)
    s, c = _sin_cos(pitch)
    m = _mul([one, zero, zero, zero, c, s, zero, -s, c], m)
    s, c = _sin_cos(roll)
    m = _mul([c, s, zero, -s, c, zero, zero, zero, one], m)
    return m


def object_matrices(records, templates) -> np.ndarray:
    """(N, 3, 3) float32 object matrices ``M`` (row-major ``m0..m8``).

    ``M = Rz(roll) * Rx(pitch) * Ry(yaw) * diag(k)`` with ``k = template scale * object scale``,
    ``Ry = [c 0 s; 0 1 0; -s 0 c]``, ``Rx = [1 0 0; 0 c s; 0 -s c]``, ``Rz = [c s 0; -s c 0; 0 0 1]``.
    Angles go to radians in single precision (``a * 3.1415927f / 180f``); sine and cosine are
    taken in double precision and rounded to single; the products are single precision.

    The exported file stores the columns of ``M`` (``m0 m3 m6  m1 m4 m7  m2 m5 m8``), i.e. the
    rows aside / up / dir of a ``World`` transform are ``M.T``.
    """
    records = np.asarray(records)
    tscale, _, _ = _template_columns(records, templates)
    return _matrices(records, tscale)


def _matrices(records, tscale) -> np.ndarray:
    k = tscale * records["scale"].astype(_F32)
    cols = _matrix_columns(normalize_angles(records["yaw"]), normalize_angles(records["pitch"]),
                           normalize_angles(records["roll"]), k)
    return np.stack(cols, axis=1).reshape(-1, 3, 3)


# --------------------------------------------------------------------------
# terrain height
# --------------------------------------------------------------------------

def _elevation(north_first: np.ndarray, u, v) -> np.ndarray:
    """Terrain elevation at the fractions ``u`` (west to east) and ``v`` (north to south)."""
    h, w = north_first.shape
    one = _F32(1.0)
    with np.errstate(invalid="ignore"):
        fx = _F32(w) * u
        fy = _F32(h) * v - one
        ok = (u >= 0) & (v >= 0) & (u <= 1) & (v <= 1) & (fy >= 0)
    fx = np.where(ok, fx, _F32(0))
    fy = np.where(ok, fy, _F32(0))
    ix = np.floor(fx.astype(np.float64)).astype(np.int64)
    iy = np.floor(fy.astype(np.float64)).astype(np.int64)
    x1 = np.maximum(np.minimum(ix + 1, w - 1), 0)
    y1 = np.maximum(np.minimum(iy + 1, h - 1), 0)
    x0 = np.maximum(np.minimum(ix, w - 2), 0)
    y0 = np.maximum(np.minimum(iy, h - 2), 0)
    a, b, c, g = north_first[y0, x0], north_first[y0, x1], north_first[y1, x1], north_first[y1, x0]
    tx = fx - x0.astype(_F32)
    ty = fy - y0.astype(_F32)
    r1 = ((a - b) * (one - tx) + b) + (c - b) * ty
    r2 = ((a - g) * (one - ty) + g) + (c - g) * tx
    return np.where(ok, np.where(ty < tx, r1, r2), _F32(0)).astype(_F32)


def terrain_height(heights, cell_size: float, x, z, *, frame_left: float = 0.0,
                   frame_bottom: float = 0.0) -> np.ndarray:
    """Terrain elevation (float32) under the point ``x`` (east), ``z`` (north) as Terrain Builder
    computes it for object placement.

    ``x`` and ``z`` are project coordinates rounded to float32; the terrain covers
    ``frame_left .. frame_left + columns * cell_size`` and ``frame_bottom .. frame_bottom +
    rows * cell_size``.  With ``u = (x - left) / width`` and ``v = (top - z) / height`` (both
    rounded to float32), ``fx = columns * u`` and ``fy = rows * v - 1``, the cell is
    ``floor(fx), floor(fy)`` in a grid whose row 0 is north, split along the diagonal from its
    north-west to its south-east sample, and the result is the plane of the triangle under the
    point, in single precision:

    * ``ty < tx``:  ``((a - b) * (1 - tx) + b) + (c - b) * ty``
    * otherwise:    ``((a - g) * (1 - ty) + g) + (c - g) * tx``

    with ``a`` = NW, ``b`` = NE, ``c`` = SE, ``g`` = SW sample and ``tx``, ``ty`` the fractions
    from the NW sample.  The result is 0 outside the terrain and wherever ``fy < 0`` (the
    northernmost row of cells).
    """
    heights = np.asarray(heights, dtype=_F32)
    rows, cols = heights.shape
    x = np.asarray(x, dtype=_F32).astype(np.float64)
    z = np.asarray(z, dtype=_F32).astype(np.float64)
    x0 = float(frame_left)
    x1 = float(frame_left) + cols * float(cell_size)
    y0 = float(frame_bottom) + rows * float(cell_size)
    y1 = float(frame_bottom)
    u = ((x - x0) / (x1 - x0)).astype(_F32)
    v = ((z - y0) / (y1 - y0)).astype(_F32)
    return _elevation(heights[::-1], u, v)


# --------------------------------------------------------------------------
# positions
# --------------------------------------------------------------------------

def _centres(records, m, bc):
    """In-memory object position (double): the stored origin plus, for auto-centred models, the
    horizontal offset of the bounding centre."""
    zero = _F32(0)
    dx = (m[:, 0, 0] * bc[:, 0] + m[:, 1, 0] * zero) + m[:, 2, 0] * (-bc[:, 2])
    dy = (m[:, 0, 2] * bc[:, 0] + m[:, 1, 2] * zero) + m[:, 2, 2] * (-bc[:, 2])
    return (records["x"].astype(np.float64) + dx.astype(np.float64),
            records["y"].astype(np.float64) - dy.astype(np.float64))


def object_centres(records, templates):
    """``(X, Y)`` float64: the position Terrain Builder holds for each object after loading a
    layer.  For a template with AutoCenter this is the model's bounding centre:
    ``X = x + (float)(m0*bc.x - m6*bc.z)``, ``Y = y - (float)(m2*bc.x - m8*bc.z)``; otherwise the
    stored origin."""
    records = np.asarray(records)
    tscale, bc, _ = _template_columns(records, templates)
    return _centres(records, _matrices(records, tscale), bc)


def _positions(records, m, bc, heights, frame, cell_size, centred: bool = False) -> np.ndarray:
    left, bottom = float(frame[0]), float(frame[1])
    if centred:
        cx, cy = records["x"].astype(np.float64), records["y"].astype(np.float64)
    else:
        cx, cy = _centres(records, m, bc)
    # rotated and scaled bounding centre (zero when the template is not auto-centred)
    ox = (m[:, 0, 1] * bc[:, 1] + m[:, 0, 0] * bc[:, 0]) + m[:, 0, 2] * bc[:, 2]
    oy = (bc[:, 1] * m[:, 1, 1] + bc[:, 0] * m[:, 1, 0]) + bc[:, 2] * m[:, 1, 2]
    oz = (m[:, 2, 1] * bc[:, 1] + m[:, 2, 0] * bc[:, 0]) + m[:, 2, 2] * bc[:, 2]
    px = (cx - ox.astype(np.float64)).astype(_F32)       # model origin, project coordinates
    pz = (cy - oz.astype(np.float64)).astype(_F32)
    e = terrain_height(heights, cell_size, px, pz, frame_left=left, frame_bottom=bottom)
    out = np.empty((records.shape[0], 3), dtype=_F32)
    out[:, 0] = (cx - left).astype(_F32)
    out[:, 1] = ((e.astype(np.float64) + records["rel_height"].astype(np.float64)) + oy.astype(np.float64)).astype(_F32)
    out[:, 2] = (cy - bottom).astype(_F32)
    return out


def object_positions(records, templates, heights, frame, cell_size: float) -> np.ndarray:
    """(N, 3) float32 exported positions ``x, y, z`` (east, up, north).

    ``frame`` is ``(left, bottom)`` of the map frame.  ``x = (float)(X - left)`` and
    ``z = (float)(Y - bottom)`` with ``X, Y`` from :func:`object_centres`.  The height is the
    terrain under the model's *origin* plus the relative height plus the y of the rotated and
    scaled bounding centre ``o = M * bc`` (zero without AutoCenter):
    ``y = (float)((double)terrain((float)(X - o.x), (float)(Y - o.z)) + rel_height + o.y)``.
    """
    records = np.asarray(records)
    tscale, bc, _ = _template_columns(records, templates)
    return _positions(records, _matrices(records, tscale), bc, np.asarray(heights, dtype=_F32), frame, cell_size)


# --------------------------------------------------------------------------
# ids, extra dword, names
# --------------------------------------------------------------------------

def object_ids(records, layer_index: int) -> np.ndarray:
    """Exported ids (uint32): ``object id | (layer_index + 1) << 24``; ``layer_index`` is the
    position of the layer among all layers (hidden ones included) sorted by layer id."""
    ids = np.asarray(np.asarray(records)["id"]).astype(np.int64) & 0xFFFFFFFF
    if not 0 <= layer_index < 255:
        raise ValueError("layer index must be 0..254")
    if ids.size and int(ids.max()) >> 24:
        raise ValueError("object id needs more than 24 bits")
    return (ids | ((layer_index + 1) << 24)).astype(np.uint32)


def object_extras(records, fill: bytes = b"\0\0\0") -> np.ndarray:
    """The dword a ``1WZD`` record has before its name (uint32).  Its low byte is flag bit 1 of
    the object when flag bit 2 is set, else flag bit 0; ``fill`` gives the three bytes Terrain
    Builder leaves undefined."""
    fill = bytes(fill)
    if len(fill) != 3:
        raise ValueError("fill must be 3 bytes")
    flags = np.asarray(np.asarray(records)["flags"]).astype(np.uint32)
    low = np.where(flags & 4, (flags >> 1) & 1, flags & 1).astype(np.uint32)
    return low | np.uint32(int.from_bytes(fill, "little") << 8)


def _under_root(path: str, root: str | None) -> str:
    """A path below ``root`` (compared case-insensitively) becomes the lower-cased remainder
    without one leading slash; any other path is returned unchanged."""
    if root:
        low, base = path.lower(), root.lower()
        if low.startswith(base):
            rest = low[len(base):]
            return rest[1:] if rest[:1] in ("\\", "/") else rest
    return path


def object_name(file: str, archive: str | None = None, *, root: str | None = None) -> str:
    """The model name written for a template with ``<File>`` ``file`` and ``<Archive>`` ``archive``.

    * with an archive: ``"ca\\" + <archive file name without folder and extension> + "\\" + file``;
    * without: ``file``, unless it lies below ``root`` (Terrain Builder's root folder setting),
      in which case the lower-cased remainder;
    * then, if the name contains ``\\ca\\`` (any case), it is cut to start at the last such ``ca\\``.
    """
    if archive:
        base = archive.replace("/", "\\").rsplit("\\", 1)[-1]
        dot = base.rfind(".")
        if dot >= 0:
            base = base[:dot]
        name = "ca\\" + base + "\\" + file
    else:
        name = _under_root(file, root)
    i = name.lower().rfind("\\ca\\")
    return name[i + 1:] if i >= 0 else name


def object_names(templates, *, root: str | None = None):
    """Exported model name of every template: a list for a sequence of templates, a dict with
    the same keys for a mapping.  See :func:`object_name`."""
    if isinstance(templates, Mapping):
        return {k: object_name(t.file, t.archive, root=root) for k, t in templates.items()}
    return [object_name(t.file, t.archive, root=root) for t in templates]


# --------------------------------------------------------------------------
# the file
# --------------------------------------------------------------------------

def export_wrp(path, *, heights, cell_size: float, frame_left: float, frame_bottom: float,
               material_index, materials, texture_cell_size: float, layers, templates,
               magic: bytes = b"1WZD", root: str | None = None, object_extra_fill: bytes = b"\0\0\0",
               terminator_pad: bytes = b"\0\0\0\0", hpp: bool = True, centred: bool = False) -> dict:
    """Write the world file Terrain Builder's "Export WRP" produces.

    * ``heights``: terrain samples, row 0 = south; written unchanged.  ``cell_size``: metres
      between samples.  ``frame_left`` / ``frame_bottom``: the map frame's origin in project
      coordinates; the terrain is taken to start there.
    * ``material_index`` (row 0 = south; a ``.v4w`` grid is north first and must be flipped) and
      ``materials``: the names of indices 1..N in order (a leading empty name, as
      ``World.materials`` has for index 0, is accepted).  ``texture_cell_size``: the header's
      cell size (metres per material cell).
    * ``layers``: iterable of ``(layer_id, hidden, records)`` with ``records`` of
      :data:`OBJECT_RECORD_DTYPE` in the layer's stored order.  Layers are sorted by id and
      numbered from 0; hidden layers keep their number but are not written.
    * ``templates``: sequence or mapping of objects with the attributes of
      :class:`ExportTemplate`, addressed by ``records["template"]``.  Objects whose template is
      missing or whose name is empty are not written.
    * ``object_extra_fill`` / ``terminator_pad``: the bytes that vary in Terrain
      Builder's output (3 per ``1WZD`` object, 4 in the closing record); zero by default.
    * ``centred``: ``x`` / ``y`` of the records are the position an object list gives (the
      bounding centre of an auto-centred model) instead of the model's origin.
    * ``hpp``: also write the empty ``<name>.hpp`` that accompanies an export without key points.

    Returns ``{"objects": count written, "skipped": count left out, "size": bytes}``.
    """
    heights = np.asarray(heights, dtype=_F32)
    frame = (frame_left, frame_bottom)
    mats = list(materials)
    if not mats or mats[0] not in ("", b""):
        mats.insert(0, "")

    ordered = sorted(enumerate(layers), key=lambda il: (il[1][0], il[0]))
    chunks = []
    extras = []
    models: list[str] = []
    model_lookup: dict[str, int] = {}
    skipped = 0
    for index, (_, (_layer_id, hidden, records)) in enumerate(ordered):
        records = np.asarray(records)
        if hidden or records.shape[0] == 0:
            continue
        used, inverse = _resolve(records, templates)
        local = np.full(len(used), -1, dtype=np.int32)
        for i, t in enumerate(used):
            name = object_name(t.file, t.archive, root=root) if t is not None else ""
            if name:
                j = model_lookup.get(name)
                if j is None:
                    j = model_lookup[name] = len(models)
                    models.append(name)
                local[i] = j
        tscale, bc, _ = _template_columns(records, templates)
        m = _matrices(records, tscale)
        objs = np.zeros(records.shape[0], dtype=OBJECT_DTYPE)
        objs["model"] = local[inverse]
        objs["id"] = object_ids(records, index).view(np.int32)
        objs["transform"][:, :3, :] = m.transpose(0, 2, 1)
        objs["transform"][:, 3, :] = _positions(records, m, bc, heights, frame, cell_size, centred)
        extra = object_extras(records, object_extra_fill)
        keep = objs["model"] >= 0
        if not keep.all():
            skipped += int((~keep).sum())
            objs, extra = objs[keep], extra[keep]
        chunks.append(objs)
        extras.append(extra)

    objects = np.concatenate(chunks) if chunks else np.zeros(0, dtype=OBJECT_DTYPE)
    extra = np.concatenate(extras) if extras else np.zeros(0, dtype=np.uint32)
    size = write_8wvr(path, heights=heights, material_index=material_index, materials=mats,
                      objects=objects, models=[n.encode("latin-1") for n in models],
                      texture_cell_size=texture_cell_size, magic=magic,
                      object_extra=extra, terminator_pad=terminator_pad)
    if hpp and not hasattr(path, "write"):
        Path(path).with_suffix(".hpp").write_bytes(b"")
    return {"objects": int(objects.shape[0]), "skipped": skipped, "size": size}

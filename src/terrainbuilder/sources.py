"""Source files of a terrain: heights (``.asc``), object lists (``.txt``), template libraries
(``.tml``)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["AscGrid", "read_asc", "ObjectList", "read_objects", "Template", "read_tml",
           "read_template_libs"]


# --------------------------------------------------------------------------
# ESRI ASCII grid
# --------------------------------------------------------------------------

@dataclass
class AscGrid:
    ncols: int
    nrows: int
    xll: float
    yll: float
    cellsize: float
    nodata: float | None
    #: heights[row, col] with row 0 = south (the file stores north first)
    heights: np.ndarray


def read_asc(path) -> AscGrid:
    path = Path(path)
    hdr: dict[str, float] = {}
    with open(path, "rb") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            parts = line.split()
            if len(parts) == 2 and parts[0][:1].isalpha():
                hdr[parts[0].decode("ascii").lower()] = float(parts[1])
            else:
                f.seek(pos)
                break
        body = f.read()
    try:
        ncols, nrows = int(hdr["ncols"]), int(hdr["nrows"])
    except KeyError as e:
        raise ValueError(f"{path}: missing ASC header field {e}") from None
    data = np.array(body.split(), dtype=np.float32)
    if data.size != ncols * nrows:
        raise ValueError(f"{path}: expected {ncols * nrows} samples, found {data.size}")
    heights = np.ascontiguousarray(data.reshape(nrows, ncols)[::-1])
    return AscGrid(ncols, nrows, hdr.get("xllcorner", hdr.get("xllcenter", 0.0)),
                   hdr.get("yllcorner", hdr.get("yllcenter", 0.0)), hdr.get("cellsize", 1.0),
                   hdr.get("nodata_value"), heights)


# --------------------------------------------------------------------------
# object lists
# --------------------------------------------------------------------------

@dataclass
class ObjectList:
    """The columns of an object list: ``"name";x;y;yaw;pitch;roll;scale;height;`` per line.

    ``x`` / ``y`` are easting / northing in metres, angles are degrees, ``height`` is relative
    to the terrain.  ``name_index`` indexes ``names`` (distinct names in order of appearance).
    """
    names: list[str]
    name_index: np.ndarray
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    pitch: np.ndarray
    roll: np.ndarray
    scale: np.ndarray
    height: np.ndarray

    def __len__(self) -> int:
        return self.name_index.size


def read_objects(path) -> ObjectList:
    raw = Path(path).read_bytes()
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    n = len(lines)
    names: list[str] = []
    lookup: dict[bytes, int] = {}
    name_index = np.empty(n, dtype=np.int32)
    nums: list[bytes] = []
    for i, ln in enumerate(lines):
        name, _, rest = ln.partition(b";")
        idx = lookup.get(name)
        if idx is None:
            idx = lookup[name] = len(names)
            names.append(name.strip().strip(b'"').decode("utf-8", "replace"))
        name_index[i] = idx
        nums.append(rest)
    vals = np.array(b"".join(nums).replace(b";", b" ").split(), dtype=np.float64)
    if n and vals.size % n:
        raise ValueError(f"{path}: lines have different numbers of columns")
    vals = vals.reshape(n, -1) if n else vals.reshape(0, 7)
    if vals.shape[1] < 7:
        raise ValueError(f"{path}: expected at least 7 numbers per line, found {vals.shape[1]}")
    return ObjectList(names, name_index, *(vals[:, i].copy() for i in range(7)))


# --------------------------------------------------------------------------
# template libraries
# --------------------------------------------------------------------------

@dataclass
class Template:
    name: str
    #: game path of the model
    file: str
    library: str = ""
    bounding_min: tuple[float, float, float] | None = None
    bounding_max: tuple[float, float, float] | None = None
    bounding_center: tuple[float, float, float] | None = None
    auto_center: bool = True
    scale: float = 1.0
    #: ``<Archive>`` text, ``None`` when the element is absent
    archive: str | None = None
    #: every simple ``<Tag>text</Tag>`` child, as text
    extra: dict = field(default_factory=dict)


_TEMPLATE_RE = re.compile(r"<Template>(.*?)</Template>", re.S)
_FIELD_RE = re.compile(r"<(\w+)>([^<]*)</\1>")
_VEC_RE = re.compile(r'<(Bounding\w+)\s+X="([^"]*)"\s+Y="([^"]*)"\s+Z="([^"]*)"\s*/>')
_LIBRARY_RE = re.compile(r'<Library\s+name="([^"]*)"')


def _unescape(s: str) -> str:
    return (s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"')
             .replace("&apos;", "'").replace("&amp;", "&"))


def _number(text, default, conv=float):
    try:
        return conv(text)
    except (TypeError, ValueError):
        return default


def read_tml(path) -> list[Template]:
    """Read one template library.  Uses regular expressions, not an XML parser: these files are
    not always well-formed XML (unescaped characters in names)."""
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    m = _LIBRARY_RE.search(text)
    lib = _unescape(m.group(1)) if m else path.stem
    out = []
    for body in _TEMPLATE_RE.findall(text):
        fields = {k: _unescape(v.strip()) for k, v in _FIELD_RE.findall(body)}
        if "Name" not in fields:
            continue
        vecs = {k: (float(x), float(y), float(z)) for k, x, y, z in _VEC_RE.findall(body)}
        out.append(Template(
            name=fields["Name"], file=fields.get("File", ""), library=lib,
            bounding_min=vecs.get("BoundingMin"), bounding_max=vecs.get("BoundingMax"),
            bounding_center=vecs.get("BoundingCenter"),
            auto_center=_number(fields.get("AutoCenter"), 1, int) != 0,
            scale=_number(fields.get("Scale"), 1.0), archive=fields.get("Archive"), extra=fields))
    return out


def read_template_libs(directory) -> dict[str, Template]:
    """All templates of all ``*.tml`` files in a directory, by lower-case name (the first file
    in name order wins)."""
    out: dict[str, Template] = {}
    for p in sorted(Path(directory).glob("*.tml")):
        for t in read_tml(p):
            out.setdefault(t.name.lower(), t)
    return out

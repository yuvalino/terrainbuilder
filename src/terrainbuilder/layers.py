"""Terrain Builder "generate layers": satellite tiles, surface-mask tiles, tile materials.

From a satellite image, a surface-mask image and a ``layers.cfg`` this module writes what
Terrain Builder writes into ``<project>\\data\\layers``:

* ``S_xxx_yyy_lco.png``  satellite tiles (RGB);
* ``M_xxx_yyy_lca.png``  surface-mask tiles (RGBA; ``_lco`` RGB in 4-material mode);
* ``P_xxx-yyy_<slots>.rvmat``  one material per tile and combination of surfaces;

and returns the material grid a WRP stores (:class:`LayersResult`).  Everything the Capraia sample exercises is reproduced
exactly (484 S and 484 M files and 1774 rvmat files byte for byte, the WRP material grid and
name list); parts the sample does not exercise are marked *not checked against Terrain Builder's output* in their
docstrings.  Converting the PNG tiles to PAA is a separate tool's job and not done here.

Single-precision steps are ``numpy.float32`` operations, so the results are bit-exact.
"""
from __future__ import annotations

import os
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Callable, Sequence

import numpy as np

from . import config as _config
from . import png as _png

__all__ = [
    "LayerSettings", "TileGrid", "DialogSampler", "TexelMappingError", "sampler", "dialog_sampler",
    "read_bmp", "read_image", "satellite_tile", "normal_tile",
    "SurfaceLayer", "LayerSet", "read_layer_set", "legend_palette", "build_colour_table",
    "MaskTile", "mask_tile", "material_cells", "cell_slot_masks", "rvmat_name", "rvmat_text",
    "satellite_name", "mask_name", "normal_name", "LayersResult", "generate_layers",
]

f32 = np.float32
_ONE = f32(1.0)
_HALF = f32(0.5)
#: weight of a pixel column/row that lies in a tile's overlap margin
_MARGIN_WEIGHT = f32(0.0099999998)
_IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
_GREY_STAGE = "#(rgb,1,1,1)color(0.5,0.5,0.5,1,cdt)"


def _rint(x) -> int:
    """Single-precision round to nearest, halves to even."""
    return int(np.rint(f32(x)))


# --------------------------------------------------------------------------
# settings and sampler
# --------------------------------------------------------------------------

@dataclass
class LayerSettings:
    """What the generator needs from a Terrain Builder project (map frame properties).

    Use :meth:`from_values` to derive the path fields from the project's output folder.
    """
    #: terrain cells per side - map frame ``gridsize``
    grid_size: int
    #: terrain cell size in metres - map frame ``gridX`` (``gridZ`` is the same value)
    cell_size: float
    #: terrain cells covered by one tile without its overlap ("G") - map frame ``satGridCellSize``
    sat_grid_cell_size: int
    #: size of one material cell in terrain cells ("S") = ``1 << segIndex`` (the map frame's
    #: "texture layer" choice; 1 on the sample).  The WRP material grid has
    #: ``grid_size // texture_layer_cells`` cells per side.
    texture_layer_cells: int = 1
    #: surfaces per tile, 4, 5 or 6 - the choice made in the generate-layers dialog (not stored
    #: in the project).  6 on the sample; 4 and 5 are not checked against Terrain Builder's output.
    max_materials: int = 6
    #: map frame edge length in metres (``mpos`` right - left).  ``None`` = grid_size * cell_size.
    frame_size: float | None = None
    #: width in pixels the map frame expects of the satellite and mask images - map frame
    #: ``imageryWidth``.  ``None`` = take the width of the image given.  An image of another
    #: width would have to be resampled, which is not implemented.
    imagery_width: int | None = None
    #: folder of the tiles as written inside rvmat texture paths and WRP material names:
    #: the map frame's ``wrpdirexport`` without the drive, plus ``\data\layers``
    #: (``ngs\isoladicapraia\data\layers``).  Lower-cased where it is used in texture paths.
    layers_prefix: str = ""
    #: directory the files are written to (``<wrpdirexport>\data\layers``)
    out_dir: str | os.PathLike | None = None
    #: directory that game paths (``layers.cfg`` ``material`` and legend ``picture``) are
    #: relative to - the ``P:`` drive of the tools
    root: str | os.PathLike | None = None
    #: suffix of satellite normal-map tiles - map frame ``normalMapSuffix``; empty means ``nohq``
    normal_suffix: str = ""

    @classmethod
    def from_values(cls, grid_size: int, cell_size: float, sat_grid_cell_size: int, *,
                    texture_layer_cells: int = 1, max_materials: int = 6,
                    frame_size: float | None = None, imagery_width: int | None = None,
                    output_root: str | os.PathLike | None = None,
                    layers_prefix: str | None = None, out_dir: str | os.PathLike | None = None,
                    root: str | os.PathLike | None = None, normal_suffix: str = "") -> "LayerSettings":
        """Build settings from plain project values.

        ``output_root`` is the map frame's ``wrpdirexport`` (``p:\\ngs\\isoladicapraia``):
        unless given explicitly, ``layers_prefix`` becomes that path without its drive plus
        ``\\data\\layers``, ``out_dir`` becomes ``<output_root>\\data\\layers`` and ``root``
        the drive of ``output_root``.
        """
        if output_root is not None:
            win = PureWindowsPath(str(output_root))
            rel = "\\".join(p for p in win.parts if p != win.anchor)
            if layers_prefix is None:
                layers_prefix = (rel + "\\" if rel else "") + "data\\layers"
            if out_dir is None:
                out_dir = Path(str(output_root)) / "data" / "layers"
            if root is None and win.anchor:
                root = win.anchor
        return cls(grid_size=int(grid_size), cell_size=float(cell_size),
                   sat_grid_cell_size=int(sat_grid_cell_size),
                   texture_layer_cells=int(texture_layer_cells), max_materials=int(max_materials),
                   frame_size=frame_size, imagery_width=imagery_width,
                   layers_prefix=(layers_prefix or "").strip("\\/"), out_dir=out_dir, root=root,
                   normal_suffix=normal_suffix)

    @property
    def cells(self) -> int:
        """Terrain cells per side covered by whole material cells."""
        s = self.texture_layer_cells
        return s * (self.grid_size // s)

    @property
    def material_grid_size(self) -> int:
        return self.grid_size // self.texture_layer_cells

    @property
    def mask_suffix(self) -> str:
        return "lca" if self.max_materials > 4 else "lco"


class TexelMappingError(ValueError):
    """The image width does not give a whole number of pixels per tile."""


@dataclass(frozen=True)
class TileGrid:
    """Tile layout for one image width, see :func:`sampler`."""
    #: tiles per side
    n: int
    #: pixels from one tile to the next (tile size without overlap)
    step: int
    #: tile edge length in pixels (smallest power of two >= step)
    tile: int
    #: overlap margin on each side in pixels, ``(tile - step) // 2``
    offset: int
    #: width of the source image in pixels
    image_width: int = 0

    def origin(self, x: int, y: int) -> tuple[int, int]:
        """Image pixel of the tile's top-left corner (may be negative)."""
        return x * self.step - self.offset, y * self.step - self.offset


def sampler(settings: LayerSettings, image_width: int) -> TileGrid:
    """Tile layout the generator uses for an image ``image_width`` pixels wide.

    Raises :class:`ValueError` when the tile grid is not a multiple of the texture layer
    size and :class:`TexelMappingError` when a tile does not cover a whole number of pixels.
    """
    g, s = int(settings.sat_grid_cell_size), int(settings.texture_layer_cells)
    if g <= 0 or s <= 0 or settings.grid_size <= 0:
        raise ValueError("grid_size, sat_grid_cell_size and texture_layer_cells must be positive")
    if g % s:
        raise ValueError(f"Final sat grid (currently {g}) must be a multiple of texture grid ({s}).")
    cells = settings.cells
    if cells <= 0:
        raise ValueError("grid_size is smaller than texture_layer_cells")
    n = (g + cells - 1) // g
    v = f32(image_width) * (f32(g) / f32(cells))
    step = _rint(v)
    if not abs(float(v) - step) < 1e-6 or step <= 0:
        raise TexelMappingError(
            f"Bad texel mapping: an image {image_width} px wide gives {float(v):g} px per tile "
            f"of {g} cells on a grid of {cells} cells; it must be a whole number")
    tile = 1
    while tile < step:
        tile *= 2
    return TileGrid(n, step, tile, (tile - step) // 2, int(image_width))


@dataclass(frozen=True)
class DialogSampler:
    """Values of the map frame's "Samplers" page, see :func:`dialog_sampler`."""
    tile_size: int               #: tile_px - desired_overlap
    tile_coverage: float         #: metres covered by tile_size
    wanted_sat_grid: float       #: the same in terrain cells (fractional)
    sat_grid_cell_size: int      #: stored in the project as ``satGridCellSize``
    effective_coverage: float    #: sat_grid_cell_size in metres
    effective_tile_size: int     #: the same in pixels
    overlap: int                 #: stored in the project as ``texoverlap`` (both sides together)
    overlap_area: float          #: percent of the tile area that is overlap
    tiles_per_row: int


def dialog_sampler(tile_px: int, desired_overlap: int, resolution: float, cell_size: float,
                   texture_layer_cells: int, terrain_size: float) -> DialogSampler:
    """The sampler numbers Terrain Builder derives in the map frame properties.

    ``tile_px`` satellite tile size in pixels, ``desired_overlap`` in pixels, ``resolution``
    metres per image pixel, ``cell_size`` metres per terrain cell, ``terrain_size`` metres.
    The satellite grid is the largest multiple of ``8 * texture_layer_cells`` or of
    ``12 * texture_layer_cells`` that fits into the tile without the desired overlap.
    Only the results for the sample project's inputs are verified on data.
    """
    tile_size = int(tile_px) - int(desired_overlap)
    coverage = tile_size * float(resolution)
    wanted = coverage / float(cell_size)

    def largest_multiple(m: int) -> int:
        i = m
        while wanted >= i:
            i += m
        return i - m

    sat_grid = max(largest_multiple(8 * texture_layer_cells), largest_multiple(12 * texture_layer_cells))
    eff_cov = sat_grid * float(cell_size)
    q = eff_cov / float(resolution)
    eff_px = int(q)
    if q - eff_px > 0.5:
        eff_px += 1
    overlap = int(tile_px) - eff_px
    area = (tile_px * tile_px - eff_px * eff_px) * 100.0 / (tile_px * tile_px)
    rows = int(np.ceil(terrain_size / eff_cov)) if eff_cov > 0 else 0
    return DialogSampler(tile_size, coverage, wanted, sat_grid, eff_cov, eff_px, overlap, area, rows)


# --------------------------------------------------------------------------
# images
# --------------------------------------------------------------------------

def read_bmp(path) -> np.ndarray:
    """Memory-map an uncompressed 24- or 32-bit BMP as ``(H, W, 3)`` RGB, row 0 = north (top).

    The result is a read-only view into the file; nothing is read until it is indexed.
    """
    path = Path(path)
    with open(path, "rb") as f:
        head = f.read(54)
    if len(head) < 54 or head[:2] != b"BM":
        raise ValueError(f"{path}: not a BMP file")
    data_off = struct.unpack_from("<I", head, 10)[0]
    width, height = struct.unpack_from("<ii", head, 18)
    bpp = struct.unpack_from("<H", head, 28)[0]
    compression = struct.unpack_from("<I", head, 30)[0]
    if bpp not in (24, 32) or compression not in (0, 3) or width <= 0 or height == 0:
        raise ValueError(f"{path}: only uncompressed 24/32-bit BMP files are supported")
    ch = bpp // 8
    stride = (width * ch + 3) & ~3
    rows = abs(height)
    mm = np.memmap(path, dtype=np.uint8, mode="r", offset=data_off, shape=(rows, stride))
    img = mm[:, :width * ch].reshape(rows, width, ch)
    if height > 0:                      # stored bottom-up
        img = img[::-1]
    return img[:, :, 2::-1]             # B, G, R -> R, G, B


def _read_png(path) -> np.ndarray:
    """A PNG as an array; with Pillow when it is there (much faster on large pictures)."""
    try:
        from PIL import Image
    except ImportError:
        return _png.read_png(path)
    limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None               # terrain pictures are far larger than its guard allows
    try:
        with Image.open(path) as im:
            if im.mode not in ("RGB", "RGBA", "L", "LA"):
                im = im.convert("RGBA" if "A" in im.mode or "transparency" in im.info else "RGB")
            return np.asarray(im)
    finally:
        Image.MAX_IMAGE_PIXELS = limit


def read_image(source) -> np.ndarray:
    """An ``(H, W, 3)`` RGB uint8 image, row 0 = north, from an array or a .bmp / .png path."""
    if isinstance(source, np.ndarray):
        img = source
    else:
        p = Path(source)
        if p.suffix.lower() == ".png":
            img = _read_png(p)
        else:
            img = read_bmp(p)
    if img.ndim == 2:
        img = img[:, :, None]
    if img.ndim != 3 or img.dtype != np.uint8:
        raise ValueError("images must be (H, W, 3) uint8 arrays")
    if img.shape[2] in (1, 2):
        img = np.repeat(img[:, :, :1], 3, axis=2)
    elif img.shape[2] == 4:
        img = img[:, :, :3]
    return img


def _window(image: np.ndarray, x0: int, y0: int, size: int) -> np.ndarray:
    """``size x size`` pixels from (x0, y0); coordinates outside the image are clamped to its edge."""
    h, w = image.shape[:2]
    xa, xb = max(x0, 0), min(x0 + size, w)
    ya, yb = max(y0, 0), min(y0 + size, h)
    if xa >= xb or ya >= yb:            # entirely outside: all pixels come from the edge
        xs = np.clip(np.arange(x0, x0 + size), 0, w - 1)
        ys = np.clip(np.arange(y0, y0 + size), 0, h - 1)
        return np.ascontiguousarray(np.asarray(image[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
                                    [np.ix_(ys - ys.min(), xs - xs.min())])
    core = np.ascontiguousarray(image[ya:yb, xa:xb])
    if xb - xa == size and yb - ya == size:
        return core
    xs = np.clip(np.arange(x0, x0 + size), xa, xb - 1) - xa
    ys = np.clip(np.arange(y0, y0 + size), ya, yb - 1) - ya
    return np.ascontiguousarray(core[np.ix_(ys, xs)])


def satellite_tile(image: np.ndarray, grid: TileGrid, x: int, y: int) -> np.ndarray:
    """Pixels of satellite tile (x, y): ``(tile, tile, 3)`` uint8.

    ``image`` is ``(H, W, 3)`` RGB with row 0 = north; ``x`` counts columns from the west,
    ``y`` rows from the **north**.  The tile is a 1:1 copy of the image starting at
    ``(x * step - offset, y * step - offset)``; pixels beyond the image repeat its outermost
    row / column.
    """
    x0, y0 = grid.origin(x, y)
    return _window(image[:, :, :3], x0, y0, grid.tile)


def normal_tile(image: np.ndarray, grid: TileGrid, x: int, y: int) -> np.ndarray:
    """Pixels of satellite normal-map tile (x, y); same rule as :func:`satellite_tile`.

    Not checked against Terrain Builder's output (the sample has no normal-map tiles).
    """
    return satellite_tile(image, grid, x, y)


def satellite_name(x: int, y: int) -> str:
    return f"S_{x:03d}_{y:03d}_lco.png"


def mask_name(x: int, y: int, max_materials: int = 6) -> str:
    return f"M_{x:03d}_{y:03d}_{'lca' if max_materials > 4 else 'lco'}.png"


def normal_name(x: int, y: int, suffix: str = "") -> str:
    """``N_xxx_yyy_<suffix>.png``; an empty suffix means ``nohq``.  Not checked against Terrain Builder's output."""
    return f"N_{x:03d}_{y:03d}_{suffix or 'nohq'}.png"


# --------------------------------------------------------------------------
# layers.cfg, legend, colour table
# --------------------------------------------------------------------------

@dataclass
class SurfaceLayer:
    """One class of ``Layers`` in layers.cfg; its position in the file is the layer index."""
    name: str
    #: layers.cfg ``texture`` (the ``_mco`` colour texture)
    texture: str
    #: layers.cfg ``material`` (game path of the surface's rvmat)
    material: str
    #: ``Stage1.texture`` of that rvmat, verbatim
    stage1: str = ""
    #: ``Stage2.texture`` of that rvmat, verbatim
    stage2: str = ""


@dataclass
class LayerSet:
    """Everything read from layers.cfg and the surface materials."""
    layers: list[SurfaceLayer]
    #: ``(r, g, b), layer index`` for every colour of ``Legend.Colors``, in file order
    pure_colors: list[tuple[tuple[int, int, int], int]] = field(default_factory=list)
    #: ``Legend.picture`` (game path)
    legend: str = ""
    #: from the first layer's material: 4 floats each
    ambient: tuple = (1.0, 1.0, 1.0, 1.0)
    diffuse: tuple = (1.0, 1.0, 1.0, 1.0)
    forced_diffuse: tuple = (0.0, 0.0, 0.0, 0.0)
    emmisive: tuple = (0.0, 0.0, 0.0, 0.0)
    #: uvTransforms as 12 floats (aside, up, dir, pos)
    texgen0: tuple = _IDENTITY
    texgen1: tuple = _IDENTITY
    texgen2: tuple = _IDENTITY
    #: names of ``Legend.Colors`` that are not layers (Terrain Builder reports
    #: "Surface <name> not defined" and ignores them)
    unknown_surfaces: list[str] = field(default_factory=list)


def _default_resolver(root) -> Callable[[str], Path]:
    def resolve(game_path: str) -> Path:
        p = str(game_path).replace("/", "\\").lstrip("\\")
        if root is None:
            raise ValueError(f"cannot locate {game_path!r}: LayerSettings.root is not set "
                             f"and no resolve function was given")
        return Path(root).joinpath(*p.split("\\"))
    return resolve


def _legend_file(path) -> Path:
    """The legend picture to read: the file named, or the .png / .bmp of the same name when the
    one named is a converted texture or missing."""
    path = Path(path)
    if path.suffix.lower() in (".png", ".bmp") and path.exists():
        return path
    for suffix in (".png", ".bmp"):
        other = path.with_suffix(suffix)
        if other.exists():
            return other
    return path


def _floats(v, n: int, what: str) -> tuple:
    if not isinstance(v, (list, tuple)) or len(v) < n:
        raise ValueError(f"{what}: expected an array of {n} numbers")
    return tuple(float(x) for x in v[:n])


def _uv_transform(stage, what: str) -> tuple:
    uv = stage.get("uvTransform") if isinstance(stage, dict) else None
    if not isinstance(uv, dict):
        raise ValueError(f"{what}: no uvTransform class")
    out: list[float] = []
    for key in ("aside", "up", "dir", "pos"):
        out.extend(_floats(uv.get(key), 3, f"{what}.uvTransform.{key}"))
    return tuple(out)


def read_layer_set(layers_cfg, resolve: Callable[[str], os.PathLike] | None = None,
                   root=None) -> LayerSet:
    """Read layers.cfg and the materials it names.

    ``resolve`` maps a game path (``ngs\\map\\data\\x.rvmat``) to a file; by default the path
    is taken relative to ``root``.  The materials must be the surface materials as they are at
    generation time: their ``Stage1`` / ``Stage2`` texture strings go verbatim into the tile
    materials.

    Shared values come from the **first** layer's material: ``ambient``, ``diffuse``,
    ``forcedDiffuse``, ``emmisive`` and the uvTransforms of ``Stage1`` and ``Stage2``.
    If that material has a ``Stage0`` class, TexGen0 takes the uvTransform of ``Stage2``
    instead of the identity (not checked against Terrain Builder's output).
    """
    resolve = resolve or _default_resolver(root)
    cfg = layers_cfg if isinstance(layers_cfg, dict) else _config.load(layers_cfg)
    layers: list[SurfaceLayer] = []
    first = None
    for name, cls in (cfg.get("Layers") or {}).items():
        if not isinstance(cls, dict):
            continue
        layer = SurfaceLayer(name, str(cls.get("texture", "")), str(cls.get("material", "")))
        mat = _config.load(resolve(layer.material))
        for attr, stage_name in (("stage1", "Stage1"), ("stage2", "Stage2")):
            stage = mat.get(stage_name)
            if isinstance(stage, dict):
                setattr(layer, attr, str(stage.get("texture", "")))
        if first is None:
            first = mat
        layers.append(layer)
    if not layers:
        raise ValueError("layers.cfg has no surface in class Layers")
    out = LayerSet(layers)
    what = layers[0].material
    out.ambient = _floats(first.get("ambient"), 4, f"{what}: ambient")
    out.diffuse = _floats(first.get("diffuse"), 4, f"{what}: diffuse")
    out.forced_diffuse = _floats(first.get("forcedDiffuse"), 4, f"{what}: forcedDiffuse")
    out.emmisive = _floats(first.get("emmisive"), 4, f"{what}: emmisive")
    out.texgen1 = _uv_transform(first.get("Stage1"), f"{what}: Stage1")
    out.texgen2 = _uv_transform(first.get("Stage2"), f"{what}: Stage2")
    if isinstance(first.get("Stage0"), dict):
        out.texgen0 = out.texgen2
    legend = cfg.get("Legend")
    if isinstance(legend, dict):
        out.legend = str(legend.get("picture", ""))
        lower = {l.name.lower(): i for i, l in reversed(list(enumerate(layers)))}
        for name, cols in (legend.get("Colors") or {}).items():
            idx = lower.get(name.lower())
            if idx is None:
                out.unknown_surfaces.append(name)
                continue
            if not isinstance(cols, list):
                continue
            for c in cols:
                rgb = _floats(c, 3, f"Legend.Colors.{name}")
                out.pure_colors.append(((int(rgb[0]), int(rgb[1]), int(rgb[2])), idx))
    return out


def legend_palette(legend: np.ndarray) -> np.ndarray:
    """Palette of a legend picture: its first pixel row with runs of equal colours collapsed."""
    row = np.asarray(legend)
    if row.ndim == 3:
        row = row[0]
    row = row[:, :3].astype(np.uint8)
    keep = np.ones(len(row), dtype=bool)
    keep[1:] = (row[1:] != row[:-1]).any(axis=1)
    return row[keep]


def build_colour_table(palette: np.ndarray, pure_colors: Sequence[tuple[tuple[int, int, int], int]]):
    """Mask colour -> surface table: arrays ``(a, b, t)`` with 32768 entries each.

    The index is the colour reduced to 5 bits per channel, ``(R >> 3) << 10 | (G >> 3) << 5 |
    (B >> 3)``.  An entry says the colour is surface ``a`` with weight ``1 - t`` and surface
    ``b`` with weight ``t``.

    Palette entries equal to a pure colour stand for that surface; entries between two such
    anchors blend linearly from one to the other; entries before the first / after the last
    anchor take that anchor's surface.  A table colour is first compared with the pure
    colours (its channels with the low three bits cleared against the pure colour as given),
    then takes the nearest palette entry (squared RGB distance, first one on a tie).

    Verified on data for legends whose colours are all pure (every ``t`` 0).  Blended legend
    colours and a legend without any pure colour are not checked against Terrain Builder's output.
    """
    palette = np.asarray(palette, dtype=np.int64).reshape(-1, 3)
    pure = [((int(c[0]), int(c[1]), int(c[2])), int(l)) for c, l in pure_colors]
    if not pure:
        raise ValueError("No pure colors defined (Legend.Colors names no known surface)")
    if len(palette) == 0:
        raise ValueError("the legend picture is empty")
    n = len(palette)
    item_a = np.zeros(n, dtype=np.int16)
    item_b = np.zeros(n, dtype=np.int16)
    item_t = np.zeros(n, dtype=f32)
    anchors: list[tuple[int, int]] = []           # (palette index, layer)
    for i, c in enumerate(palette.tolist()):
        for pc, layer in pure:
            if pc == tuple(c):
                anchors.append((i, layer))
                break
    if not anchors:
        pc = np.array([p for p, _ in pure], dtype=np.int64)
        d = ((palette[:, None, :] - pc[None, :, :]) ** 2).sum(axis=2)
        near = np.array([l for _, l in pure], dtype=np.int16)[np.argmin(d, axis=1)]
        item_a[:] = near
        item_b[:] = near
    else:
        i0, l0 = anchors[0]
        item_a[:i0] = item_b[:i0] = l0
        i1, l1 = anchors[-1]
        item_a[i1:] = item_b[i1:] = l1
        for (ia, la), (ib, lb) in zip(anchors, anchors[1:]):
            item_a[ia] = item_b[ia] = la
            item_a[ib] = item_b[ib] = lb
            inv = _ONE / f32(ib - ia)
            for k in range(1, ib - ia):
                item_a[ia + k], item_b[ia + k], item_t[ia + k] = la, lb, f32(k) * inv
    q = np.rint(np.arange(32, dtype=f32) * f32(8.2258062)).astype(np.int64)
    r, g, b = np.meshgrid(q, q, q, indexing="ij")
    cols = np.stack([r.ravel(), g.ravel(), b.ravel()], axis=1)          # index r<<10 | g<<5 | b
    near = np.argmin(((cols[:, None, :] - palette[None, :, :]) ** 2).sum(axis=2), axis=1)
    tab_a, tab_b, tab_t = item_a[near].copy(), item_b[near].copy(), item_t[near].copy()
    masked = cols & 0xF8
    for pc, layer in reversed(pure):                                    # the first match wins
        m = (masked == np.array(pc, dtype=np.int64)).all(axis=1)
        tab_a[m] = layer
        tab_b[m] = layer
        tab_t[m] = 0
    return tab_a, tab_b, tab_t


# --------------------------------------------------------------------------
# mask tile
# --------------------------------------------------------------------------

@dataclass
class MaskTile:
    #: ``(tile, tile, 4)`` RGBA, or ``(tile, tile, 3)`` RGB in 4-material mode
    pixels: np.ndarray
    #: layer index of every slot of the tile, in slot order
    slots: list[int]
    #: ``(tile, tile, len(slots))`` uint8: weight of every slot at every pixel, 0..255
    weights: np.ndarray


def _sequential_sums(keys: np.ndarray, values: np.ndarray, size: int) -> np.ndarray:
    """Per key, the single-precision sum of its values added one by one in array order."""
    out = np.zeros(size, dtype=f32)
    for k in np.unique(keys):
        if k < 0:
            continue
        sel = values[keys == k]
        if sel.size:
            out[k] = np.cumsum(sel, dtype=f32)[-1]
    return out


def _shift(arr: np.ndarray, dy: int, dx: int, fill) -> np.ndarray:
    """``out[y, x] = arr[y + dy, x + dx]`` where that exists, else ``fill``."""
    h, w = arr.shape
    out = np.full_like(arr, fill)
    ya, yb = max(0, -dy), min(h, h - dy)
    xa, xb = max(0, -dx), min(w, w - dx)
    out[ya:yb, xa:xb] = arr[ya + dy:yb + dy, xa + dx:xb + dx]
    return out


def _six_slot_order(a, b, t, weight, order: list[int], n_layers: int) -> list[int]:
    """Slot order of a tile that uses six surfaces in 6-material mode.

    The two surfaces that touch least (smallest sum of pixel-neighbourhood weights) go to
    slots 3 and 5, the least used remaining one to slot 4, the other three to slots 0..2 by
    ascending layer index.  Not checked against Terrain Builder's output (no sample tile has six surfaces).
    """
    L = n_layers
    size = a.shape[0]
    a = a.astype(np.int32)
    b = b.astype(np.int32)
    col = np.broadcast_to(np.arange(size, dtype=np.int32)[None, :], a.shape)
    row = np.broadcast_to(np.arange(size, dtype=np.int32)[:, None], a.shape)
    keys: list[np.ndarray] = []
    vals: list[np.ndarray] = []

    def add(k, v, valid=None):
        if valid is not None:
            v = np.where(valid, v, f32(0))
        if not v.any():
            return
        keys.append(np.where(v != 0, k, -1).astype(np.int16).ravel())
        vals.append(v.astype(f32).ravel())

    blend = t > 0
    if blend.any():
        d = np.abs(t - _HALF)
        v = _ONE - (d + d) * weight
        add(a + b * L, v, blend)
        add(b + a * L, v, blend)
    one_t = _ONE - t
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            valid = (_shift(np.ones(a.shape, dtype=np.int8), dy, dx, 0) == 1)
            # the neighbour is left out when its row and its column both equal the pixel's column
            valid &= ~((row + dy == col) & (col + dx == col))
            na = _shift(a, dy, dx, 0)
            nb = _shift(b, dy, dx, 0)
            nt = _shift(t, dy, dx, f32(0))
            v1 = (one_t * (_ONE - nt)) * weight
            v2 = (t * (_ONE - nt)) * weight
            v3 = (nt * one_t) * weight
            v4 = (t * nt) * weight
            add(a + na * L, v1, valid)
            add(na + a * L, v1, valid)
            add(b + na * L, v2, valid)
            add(na + b * L, v2, valid)
            add(a + nb * L, v3, valid)
            add(nb + a * L, v3, valid)
            add(b + nb * L, v4, valid)
            add(nb + b * L, v4, valid)
    if keys:
        adj = _sequential_sums(np.stack(keys, axis=1).ravel(), np.stack(vals, axis=1).ravel(), L * L)
    else:
        adj = np.zeros(L * L, dtype=f32)
    best = f32(np.finfo(np.float32).max)
    px = pz = -1
    n = len(order)
    for zi in range(n - 1, -1, -1):
        for xi in range(zi - 1, -1, -1):
            v = adj[order[xi] + order[zi] * L]
            if v < best:
                best = v
                px, pz = order[xi], order[zi]
                if v <= 0:
                    break
    third = next((l for l in reversed(order) if l != px and l != pz), -1)
    rest = sorted(l for l in order if l not in (px, pz, third))
    return rest + [px, third, pz]


def mask_tile(image: np.ndarray, grid: TileGrid, x: int, y: int, table, layer_count: int,
              max_materials: int = 6) -> MaskTile:
    """Surface-mask tile (x, y) from the mask image (``(H, W, 3)`` RGB, row 0 = north).

    ``table`` is the result of :func:`build_colour_table`, ``layer_count`` the number of
    surfaces in layers.cfg.  The source window is the same as for :func:`satellite_tile`.

    * Every surface's use in the tile is summed (pixels in the overlap margin count 0.01 per
      axis); the ``max_materials`` most used ones are kept and get slots by ascending layer
      index.
    * A pixel of slot 0 is black; slots 1 and 2 are red and green; slots 3, 4 and 5 are blue
      with alpha 255, 128 and 0.
    * In tiles with more than four surfaces alpha is spread up to 8 pixels from blue pixels
      into pixels without blue.

    Verified on data: tiles of one to five surfaces in 6-material mode with unblended
    colours.  Not checked against Terrain Builder's output: six surfaces in a tile, surfaces dropped beyond
    ``max_materials``, blended legend colours, 4-material mode (RGB output).
    """
    if max_materials < 4:
        raise ValueError(f"Bad materials count ({max_materials}).")
    tab_a, tab_b, tab_t = table
    size, step, off = grid.tile, grid.step, grid.offset
    x0, y0 = grid.origin(x, y)
    src = _window(image[:, :, :3], x0, y0, size)
    idx = ((src[:, :, 0].astype(np.int32) >> 3) << 10) | ((src[:, :, 1].astype(np.int32) >> 3) << 5) \
        | (src[:, :, 2] >> 3)
    present = np.flatnonzero(np.bincount(idx.ravel(), minlength=32768))
    ua = tab_a[present].astype(np.int64)
    ub = tab_b[present].astype(np.int64)
    ut = tab_t[present].astype(f32)
    blended = bool((ut != 0).any())

    # --- use of every surface, pixels added one by one in row-major order
    c = np.arange(size)
    wv = np.where((c <= off) | (c > off + step), _MARGIN_WEIGHT, _ONE).astype(f32)
    lut = np.zeros(32768, dtype=np.int16)
    lut[present] = np.arange(len(present))
    code = lut[idx]                                   # per pixel: position in `present`
    if len(present) == 1 and not blended:
        use = np.zeros(layer_count, dtype=f32)
        use[ua[0]] = np.cumsum(((_ONE - ut[0]) * wv[None, :] * wv[:, None]).ravel(), dtype=f32)[-1]
    elif not blended:
        ca = ((_ONE - ut)[code] * wv[None, :]) * wv[:, None]
        use = _sequential_sums(ua[code].ravel(), ca.ravel(), layer_count)
    else:
        ca = ((_ONE - ut)[code] * wv[None, :]) * wv[:, None]
        cb = (ut[code] * wv[None, :]) * wv[:, None]
        use = _sequential_sums(np.stack([ua[code].ravel(), ub[code].ravel()], axis=1).ravel(),
                               np.stack([ca.ravel(), cb.ravel()], axis=1).ravel(), layer_count)
    order = sorted(range(layer_count), key=lambda l: (-float(use[l]), l))
    n = min(layer_count, max_materials)
    for i in range(n):
        if use[order[i]] <= 0:
            n = i
            break
    kept = order[:n]
    if max_materials == 6 and n == 6:
        weight = wv[:, None] * wv[None, :]
        slots = _six_slot_order(ua[code], ub[code], ut[code], weight, kept, layer_count)
    else:
        slots = sorted(kept)
    slot_of = np.full(layer_count, -1, dtype=np.int64)
    for i, l in enumerate(slots):
        slot_of[l] = i

    # --- colour of every distinct source colour
    K = 6 if max_materials > 4 else 4
    u = len(present)
    w = np.zeros((u, K), dtype=f32)
    rows = np.arange(u)
    sa, sb = slot_of[ua], slot_of[ub]
    m = sa >= 0
    w[rows[m], sa[m]] += (_ONE - ut)[m]
    m = sb >= 0
    w[rows[m], sb[m]] += ut[m]
    total = ((w[:, 0] + w[:, 1]) + w[:, 2]) + w[:, 3]
    for k in range(4, K):
        total = total + w[:, k]
    zero = total == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        w = w * (_ONE / total)[:, None]
        w[zero] = _ONE / f32(K)
        wbytes = np.clip(np.rint(w * f32(255)), 0, 255).astype(np.uint8)
        c3 = w[:, 3].copy()
        for k in range(4, K):
            c3 = c3 * (_ONE - w[:, k]) + w[:, k]
        d = _ONE - c3
        c2 = np.where(d > 0, w[:, 2] / d, f32(0)).astype(f32)
        e = (_ONE - c2) * d
        c1 = np.where(e > 0, w[:, 1] / e, f32(0)).astype(f32)
        if K == 6:
            ratio = np.where(w[:, 4] <= 0, _ONE, w[:, 5] / (w[:, 5] + w[:, 4])).astype(f32)
            high = ratio * _HALF + _HALF
            low = np.where(w[:, 3] <= 0, _HALF, (w[:, 4] / (w[:, 4] + w[:, 3])) * _HALF).astype(f32)
            hsel = np.where(w[:, 3] < w[:, 5], high, low).astype(f32)
            hsel[c3 == 0] = 0
            alpha = np.clip(np.rint((_ONE - hsel) * f32(255)), 0, 255).astype(np.uint8)

    def to_byte(v):
        return np.clip(np.rint(v * f32(255)), 0, 255).astype(np.uint8)

    if K == 6:
        colours = np.stack([to_byte(c1), to_byte(c2), to_byte(c3), alpha], axis=1)
    else:
        colours = np.stack([to_byte(c1), to_byte(c2), to_byte(c3)], axis=1)
    pixels = colours[code]
    weights = wbytes[:, :max(n, 1)][code] if n else np.zeros((size, size, 0), dtype=np.uint8)

    # --- alpha means nothing without blue: spread it from blue pixels into their surroundings
    if max_materials > 4 and n > 4:
        blue = pixels[:, :, 2] != 0
        al = pixels[:, :, 3].copy()
        mark = np.zeros((size, size), dtype=bool)
        for _ in range(8):
            source = blue | mark
            target = ~blue & ~mark
            cur = al.copy()
            changed = np.zeros((size, size), dtype=bool)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    s_here = _shift(source, dy, dx, False)
                    s_alpha = _shift(al, dy, dx, 0)
                    hit = target & s_here
                    changed |= hit & (s_alpha != cur)
                    cur[hit] = s_alpha[hit]
            al = cur
            mark = mark | changed
            if not changed.any():
                break
        pixels = pixels.copy()
        pixels[:, :, 3] = al
    return MaskTile(np.ascontiguousarray(pixels), list(slots), np.ascontiguousarray(weights))


# --------------------------------------------------------------------------
# material cells and rvmat files
# --------------------------------------------------------------------------

def material_cells(settings: LayerSettings, grid: TileGrid):
    """Pixel spans of a tile's material cells: ``(x0, x1, y0, y1)`` index arrays.

    A tile has ``G / S`` material cells per side.  ``x0[i]:x1[i]`` is the pixel column range
    of local column ``i`` (west to east), ``y0[j]:y1[j]`` the pixel row range of local row
    ``j`` counted from the **south** edge of the tile.  The first and last cell of each axis
    include the overlap margin.
    """
    G, S = settings.sat_grid_cell_size, settings.texture_layer_cells
    size, off = grid.tile, grid.offset
    ppc = f32(grid.step) / f32(G)
    cw = int(f32(S) * ppc + _HALF)
    x0, x1, y0, y1 = [], [], [], []
    for cc in range(0, G, S):
        px = int(f32(cc) * ppc + _HALF)
        if cc <= 0:
            pw = cw + off
        else:
            px += off
            pw = cw if cc < G - S else cw + off
        px = min(max(px, 0), size - 1)
        pw = min(pw, size - px)
        x0.append(px)
        x1.append(px + pw)
        py = int(f32(G - S - cc) * ppc + _HALF)
        if cc >= G - S:
            ph = cw + off
        else:
            py += off
            ph = cw if cc != 0 else cw + off
        py = min(max(py, 0), size - 1)
        ph = min(ph, size - py)
        y0.append(py)
        y1.append(py + ph)
    return (np.array(x0), np.array(x1), np.array(y0), np.array(y1))


def cell_slot_masks(weights: np.ndarray, spans) -> np.ndarray:
    """Per material cell of a tile the set of slots in use, as a bit mask (bit k = slot k).

    ``weights`` is :attr:`MaskTile.weights`, ``spans`` the result of :func:`material_cells`.
    Result ``[j, i]`` with j from the south, i from the west.  A slot is in use when any pixel
    of the cell's span has a non-zero weight for it.
    """
    x0, x1, y0, y1 = spans
    h, w, n = weights.shape
    out = np.zeros((len(y0), len(x0)), dtype=np.int64)
    for k in range(n):
        plane = weights[:, :, k]
        lo, hi = int(plane.min()), int(plane.max())
        if lo > 0:
            out |= 1 << k
            continue
        if hi == 0:
            continue
        integral = np.zeros((h + 1, w + 1), dtype=np.int64)
        np.cumsum(np.cumsum(plane, axis=0, dtype=np.int64), axis=1, out=integral[1:, 1:])
        sums = (integral[np.ix_(y1, x1)] - integral[np.ix_(y0, x1)]
                - integral[np.ix_(y1, x0)] + integral[np.ix_(y0, x0)])
        out |= (sums > 0).astype(np.int64) << k
    return out


def rvmat_name(x: int, y: int, slot_layers: Sequence[int]) -> str:
    """``P_xxx-yyy`` + one part per slot of the tile: ``_Lnn`` (layer index) or ``_N`` (slot
    not used by this material) + ``.rvmat``."""
    return f"P_{x:03d}-{y:03d}" + "".join("_N" if l < 0 else f"_L{l:02d}" for l in slot_layers) + ".rvmat"


def _fmt(v) -> str:
    return "%.8g" % float(f32(v))


def rvmat_text(settings: LayerSettings, grid: TileGrid, x: int, y: int,
               slot_layers: Sequence[int], layer_set: LayerSet, image_ext: str = ".png") -> bytes:
    """Bytes of the tile material for tile (x, y).

    ``image_ext`` is the extension the tile images are named with: ``".png"`` as Terrain Builder
    writes it, or ``".paa"`` when the tiles are written as textures.

    ``slot_layers`` has one entry per slot of the tile: the layer index, or -1 for a slot this
    material does not use.  Lines end with CR LF, indentation is one tab, numbers are the
    single-precision value printed with up to 8 significant digits.

    Verified on data for ``max_materials`` 6.  The 5-material text (``TerrainSNX`` and an
    extra ``Stage14`` with the normal-map tile) and the 4-material text (``Terrain<bits>``,
    three stages per used slot) are not checked against Terrain Builder's output.
    """
    G, mm = settings.sat_grid_cell_size, settings.max_materials
    prefix = settings.layers_prefix.strip("\\/")
    rel = (prefix + "\\" if prefix else "").lower()
    tile_m = f32(G) * f32(settings.cell_size)
    k = (_ONE / tile_m) * (f32(grid.step) / f32(grid.tile))
    neg = -k
    north = f32(settings.grid_size) * f32(settings.cell_size) - f32(y) * tile_m
    margin = f32(grid.offset) / f32(grid.tile)
    pos_x = margin - k * (f32(x) * tile_m)
    pos_y = margin - neg * north
    world = (k, 0, 0, 0, 0, f32(np.sqrt(np.abs(neg * k))), 0, neg, 0, pos_x, pos_y, 0)
    L: list[str] = []

    def tile(name: str) -> str:
        return rel + (name[:-4] + image_ext).lower()

    def arr(name, vals):
        L.append("%s[]={%s};" % (name, ",".join(_fmt(v) for v in vals)))

    def stage(num, tex, gen):
        L.extend(["class Stage%d" % num, "{", '\ttexture="%s";' % tex, "\ttexGen=%d;" % gen, "};"])

    def texgen(num, source, m):
        L.extend(["class TexGen%d" % num, "{", '\tuvSource="%s";' % source, "\tclass uvTransform", "\t{"])
        for i, key in enumerate(("aside", "up", "dir", "pos")):
            L.append("\t\t%s[]={%s};" % (key, ",".join(_fmt(v) for v in m[3 * i:3 * i + 3])))
        L.extend(["\t};", "};"])

    arr("ambient", layer_set.ambient)
    arr("diffuse", layer_set.diffuse)
    arr("forcedDiffuse", layer_set.forced_diffuse)
    arr("emmisive", layer_set.emmisive)
    arr("specular", (0, 0, 0, 0))
    L.append("specularPower=0;")
    stage(0, tile(satellite_name(x, y)), 3)
    stage(1, tile(mask_name(x, y, mm)), 4)
    texgen(3, "worldPos", world)
    texgen(4, "worldPos", world)
    texgen(0, "tex", layer_set.texgen0)
    texgen(1, "tex", layer_set.texgen1)
    texgen(2, "tex", layer_set.texgen2)
    layers = layer_set.layers
    if mm > 4:
        L.append('PixelShaderID="%s";' % ("TerrainSNX" if mm == 5 else "TerrainX"))
        L.append('VertexShaderID="Terrain";')
        stage(2, _GREY_STAGE, 0)
        num = 3
        for l in slot_layers:
            stage(num, layers[l].stage1 if l >= 0 else "", 1)
            stage(num + 1, layers[l].stage2 if l >= 0 else "", 2)
            num += 2
        if mm == 5:
            stage(14, tile(normal_name(x, y, settings.normal_suffix)), 3)
    else:
        bits = sum(1 << i for i, l in enumerate(slot_layers) if l >= 0)
        L.append('PixelShaderID="Terrain%d";' % bits)
        L.append('VertexShaderID="Terrain";')
        num = 2
        for l in slot_layers:
            if l < 0:
                continue
            stage(num, layers[l].texture, 0)
            stage(num + 1, layers[l].stage1, 1)
            stage(num + 2, layers[l].stage2, 2)
            num += 3
    return ("\r\n".join(L) + "\r\n").encode("latin-1", "replace")


# --------------------------------------------------------------------------
# the whole step
# --------------------------------------------------------------------------

@dataclass
class LayersResult:
    #: ``uint16 [row, col]``, row 0 = **south**; index into ``materials``, 0 = no material.
    #: One entry per material cell (``grid_size // texture_layer_cells`` per side).
    material_index: np.ndarray
    #: material names in WRP order; entry 0 is the empty "no material" name, the others are
    #: ``<layers_prefix>\P_xxx-yyy_....rvmat`` in ascending order of the name
    materials: list[str]
    #: every file written, in tile order (rows from the north, west to east; per tile S, N, M, P)
    files: list[Path]
    #: tile layout used for the mask image (or the satellite image when there is no mask)
    grid: TileGrid | None = None
    #: per generated tile ``(x, y)`` the layer index of each slot
    tile_slots: dict = field(default_factory=dict)


def _check_image(settings: LayerSettings, img: np.ndarray, what: str) -> TileGrid:
    h, w = img.shape[:2]
    if h != w:
        raise NotImplementedError(f"{what} image is {w}x{h}: only square images are supported")
    if settings.imagery_width is not None and w != settings.imagery_width:
        raise NotImplementedError(
            f"{what} image is {w} px wide but the map frame expects {settings.imagery_width} px: "
            f"Terrain Builder resamples the image in that case, which is not implemented")
    return sampler(settings, w)


def generate_layers(settings: LayerSettings, satellite, mask, layers_cfg, out_dir=None, *,
                    tiles=None, write_png: bool = True, progress=None,
                    resolve: Callable[[str], os.PathLike] | None = None, normal=None,
                    fallback_tiles=None, clean: bool = False, workers: int | None = None,
                    image_format: str = "png") -> LayersResult:
    """Write satellite tiles, mask tiles and tile materials like Terrain Builder does.

    ``satellite`` / ``mask``
        ``(H, W, 3)`` RGB arrays with row 0 = north, or paths of .bmp (memory-mapped) or
        .png files.  ``None`` skips that part: without ``mask`` no M tiles and no materials
        are produced and the material grid stays 0.
    ``layers_cfg``
        path of layers.cfg (or an already parsed config).  Material and legend paths in it
        are located with ``resolve(game_path)``, by default below ``settings.root``.
    ``out_dir``
        where the files go; defaults to ``settings.out_dir``.
    ``tiles``
        iterable of ``(x, y)`` (x from the west, y from the north) to restrict the run; cells
        of other tiles keep index 0 in the result.
    ``write_png``
        ``False`` skips the S / N / M image files; rvmat files and the material grid are still
        produced.
    ``progress``
        called as ``progress(done, total)`` after every tile.
    ``normal``
        optional satellite normal-map image, written as ``N_xxx_yyy_<suffix>.png`` (not
        verified on data).
    ``fallback_tiles``
        tiles that get no mask image and a single material ``P_xxx-yyy_L00.rvmat`` (first
        surface only) for all their cells - what Terrain Builder does for tiles marked in its
        tile mask (not checked against Terrain Builder's output).
    ``clean``
        delete existing .png and .paa files of the kinds being generated (``S_`` with a
        satellite image, ``M_`` and ``P_xxx-yyy*.rvmat`` with a mask, ``N_`` with a normal map)
        for the tiles being generated first.
    ``workers``
        number of threads; tiles are independent and the result does not depend on it.
    ``image_format``
        ``"png"`` (default here), ``"paa"`` (the tiles as textures) or ``"both"``.  The tile
        materials name the tiles as ``.paa`` when only textures are written, else as ``.png``
        (as Terrain Builder writes them).

    Material numbering: Terrain Builder's own numbering during generation depends on thread
    timing, but what it stores (and a WRP contains) is the set of names in use sorted
    ascending, numbered from 1.  That is what :attr:`LayersResult.materials` and
    :attr:`LayersResult.material_index` hold.
    """
    if settings.max_materials < 4:
        raise ValueError(f"Bad materials count ({settings.max_materials}).")
    kinds = {"png": ("png",), "paa": ("paa",), "both": ("png", "paa")}.get(str(image_format).lower())
    if kinds is None:
        raise ValueError(f"image_format must be \"png\", \"paa\" or \"both\", not {image_format!r}")
    if "paa" in kinds:
        import paa as _paa
    image_ext = ".paa" if kinds == ("paa",) else ".png"      # what the tile materials name
    out_dir = out_dir if out_dir is not None else settings.out_dir
    if out_dir is None:
        raise ValueError("no output directory (out_dir or LayerSettings.out_dir)")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    resolve = resolve or _default_resolver(settings.root)
    mm = settings.max_materials
    G, S = settings.sat_grid_cell_size, settings.texture_layer_cells

    sat_img = sat_grid = nrm_img = nrm_grid = msk_img = msk_grid = None
    if satellite is not None:
        sat_img = read_image(satellite)
        sat_grid = _check_image(settings, sat_img, "satellite")
    if normal is not None:
        nrm_img = read_image(normal)
        nrm_grid = _check_image(settings, nrm_img, "normal map")
    layer_set = table = spans = None
    if mask is not None:
        msk_img = read_image(mask)
        msk_grid = _check_image(settings, msk_img, "surface mask")
        layer_set = read_layer_set(layers_cfg, resolve)
        if not layer_set.legend:
            raise ValueError("layers.cfg has no Legend.picture")
        legend = read_image(_legend_file(resolve(layer_set.legend)))
        table = build_colour_table(legend_palette(legend), layer_set.pure_colors)
        spans = material_cells(settings, msk_grid)
    grid = msk_grid or sat_grid or nrm_grid
    if grid is None:
        raise ValueError("nothing to do: no satellite, normal or mask image")
    n = grid.n
    if tiles is None:
        todo = [(x, y) for y in range(n) for x in range(n)]
    else:
        todo = sorted({(int(x), int(y)) for x, y in tiles}, key=lambda t: (t[1], t[0]))
        for x, y in todo:
            if not (0 <= x < n and 0 <= y < n):
                raise ValueError(f"tile ({x}, {y}) is outside the {n}x{n} tile grid")
    fallback = {(int(x), int(y)) for x, y in (fallback_tiles or ())}

    if clean:
        for x, y in todo:
            pats = []
            if satellite is not None:
                pats.append(f"S_{x:03d}_{y:03d}_lco.*")
            if mask is not None:
                pats.append(f"M_{x:03d}_{y:03d}_lc?.*")
            if normal is not None:
                pats.append(f"N_{x:03d}_{y:03d}_*.*")
            for pat in pats:
                for p in out.glob(pat):
                    if p.suffix.lower() in (".png", ".paa"):
                        p.unlink()
            if mask is not None:
                for p in out.glob(f"P_{x:03d}-{y:03d}*.rvmat"):
                    p.unlink()

    cells = settings.cells
    per_tile = G // S
    # material cells of a tile that lie on the map: local index ranges (rows from the south)
    def local_range(first_cell: int):
        loc = np.arange(per_tile) * S + first_cell
        ok = (loc >= 0) & (loc < cells)
        return ok, loc // S

    def emit(name: str, pixels) -> list[Path]:
        written = []
        if "png" in kinds:
            p = out / name
            p.write_bytes(_png.encode_png(pixels))
            written.append(p)
        if "paa" in kinds:
            p = (out / name).with_suffix(".paa")
            p.write_bytes(_paa.encode(pixels, p.name).to_bytes())
            written.append(p)
        return written

    def job(xy):
        x, y = xy
        files: list[Path] = []
        if sat_img is not None and write_png:
            files += emit(satellite_name(x, y), satellite_tile(sat_img, sat_grid, x, y))
        if nrm_img is not None and write_png:
            files += emit(normal_name(x, y, settings.normal_suffix), normal_tile(nrm_img, nrm_grid, x, y))
        if msk_img is None:
            return xy, files, None, None, None
        ok_x, gi = local_range(G * x)
        ok_y, gj = local_range(cells - G * (y + 1))
        if (x, y) in fallback:
            slots = [0]
            masks = np.ones((per_tile, per_tile), dtype=np.int64)
        else:
            mt = mask_tile(msk_img, msk_grid, x, y, table, len(layer_set.layers), mm)
            if write_png:
                files += emit(mask_name(x, y, mm), mt.pixels)
            slots = mt.slots
            masks = cell_slot_masks(mt.weights, spans)
        masks = masks[np.ix_(ok_y, ok_x)]
        names = {}
        for bits in np.unique(masks).tolist():
            used = [l if bits >> k & 1 else -1 for k, l in enumerate(slots)]
            name = rvmat_name(x, y, used)
            p = out / name
            p.write_bytes(rvmat_text(settings, msk_grid, x, y, used, layer_set, image_ext))
            files.append(p)
            names[bits] = name
        return xy, files, (gj[ok_y], gi[ok_x], masks), names, slots

    if workers is None:
        workers = min(8, os.cpu_count() or 1)
    results = []
    if workers > 1 and len(todo) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, res in enumerate(pool.map(job, todo)):
                results.append(res)
                if progress is not None:
                    progress(i + 1, len(todo))
    else:
        for i, xy in enumerate(todo):
            results.append(job(xy))
            if progress is not None:
                progress(i + 1, len(todo))

    side = settings.material_grid_size
    index = np.zeros((side, side), dtype=np.uint16)
    files: list[Path] = []
    tile_slots = {}
    prefix = settings.layers_prefix.strip("\\/")
    lead = prefix + "\\" if prefix else ""
    all_names = sorted({lead + nm for _, _, _, names, _ in results if names for nm in names.values()})
    if len(all_names) > 0xFFFF:
        raise ValueError(f"{len(all_names)} tile materials do not fit a 16-bit material index")
    number = {nm: i + 1 for i, nm in enumerate(all_names)}
    for xy, tile_files, placed, names, slots in results:
        files.extend(tile_files)
        if placed is None:
            continue
        tile_slots[xy] = list(slots)
        rows, cols, masks = placed
        if rows.size == 0 or cols.size == 0:
            continue
        lut = np.zeros(int(masks.max()) + 1, dtype=np.uint16)
        for bits, nm in names.items():
            lut[bits] = number[lead + nm]
        index[np.ix_(rows, cols)] = lut[masks]
    return LayersResult(index, [""] + all_names, files, grid, tile_slots)

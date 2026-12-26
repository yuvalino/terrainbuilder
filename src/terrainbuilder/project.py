"""A terrain described by ``terrainbuilder.toml``: its map frame, sources and what to build.

    project = Project.load("terrainbuilder.toml")
    project.build()                         # everything; unchanged steps are skipped
    project.build(["wrp"])                  # only the world file

The file (paths are relative to its folder; see the README for every key):

    [mapframe]
    name = "mymap"
    output = "P:/me/mymap"          # the world file goes here, the tiles into data/layers below
    easting = 200000.0
    northing = 0.0

    [terrain]
    grid_size = 1024                # samples per side
    cell_size = 10.0                # metres between samples
    heightfield = "source/heightfield.asc"

    [imagery]
    satellite = "source/satellite.png"
    mask = "source/layermask.png"
    layers_cfg = "source/layers.cfg"
    tile_size = 512                 # pixels
    overlap = 16                    # pixels wanted

    [objects]
    templates = "source/TemplateLibs"
    [[objects.layer]]
    name = "trees"
    file = "source/objects/trees.txt"
"""
from __future__ import annotations

import os
import struct
import tomllib
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

import numpy as np

from . import export as _export
from . import layers as _layers
from .cache import Cache, make_key
from .export import OBJECT_RECORD_DTYPE
from .models import ModelError, ModelReader, is_model_path
from .sources import Template, read_asc, read_objects, read_template_libs

__all__ = ["ProjectError", "ObjectLayer", "Project", "DEFAULT_FILE", "TARGETS"]

DEFAULT_FILE = "terrainbuilder.toml"

#: What :meth:`Project.build` can make: satellite tiles; surface-mask tiles and tile
#: materials; the world file.
TARGETS = ("satellite", "layermask", "wrp")

#: changes whenever a new version would write different files from the same input
_CACHE_FORMAT = 2

_KNOWN = {
    "mapframe": {"name", "output", "game_path", "easting", "northing", "drive"},
    "terrain": {"grid_size", "cell_size", "heightfield"},
    "imagery": {"satellite", "mask", "normal", "layers_cfg", "width", "tile_size", "overlap",
                "sat_grid_cell_size", "texture_layer_cells", "max_materials", "normal_suffix", "output",
                "format"},
    "objects": {"templates", "layer"},
    "wrp": {"file", "format"},
}


class ProjectError(ValueError):
    pass


@dataclass
class ObjectLayer:
    name: str
    file: Path
    hidden: bool = False


def _image_width(path) -> int:
    with open(path, "rb") as f:
        head = f.read(32)
    if head[:2] == b"BM":
        return abs(struct.unpack_from("<i", head, 18)[0])
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack_from(">I", head, 16)[0]
    raise ProjectError(f"{path}: not a .bmp or .png image")


@dataclass
class Project:
    """The values of a ``terrainbuilder.toml``.  Paths are absolute once loaded."""
    name: str
    #: folder the world file is written to; the tiles go to ``data\\layers`` below it
    output: Path
    grid_size: int
    cell_size: float
    #: project coordinates of the map frame's left / bottom edge
    easting: float = 200000.0
    northing: float = 0.0
    heightfield: Path | None = None
    satellite: Path | None = None
    mask: Path | None = None
    normal: Path | None = None
    layers_cfg: Path | None = None
    #: width in pixels the satellite and mask images must have (``None``: whatever they have)
    imagery_width: int | None = None
    #: terrain cells covered by one tile without its overlap; ``None``: derived from
    #: ``tile_size`` and ``overlap``
    sat_grid_cell_size: int | None = None
    tile_size: int = 512
    overlap: int = 16
    #: size of one material cell in terrain cells
    texture_layer_cells: int = 1
    #: surfaces per tile: 4, 5 or 6
    max_materials: int = 6
    normal_suffix: str = ""
    #: how the tiles are written: ``"paa"`` (textures), ``"png"`` or ``"both"``
    image_format: str = "paa"
    #: folder that game paths (materials named by layers.cfg) are below; default: the drive of
    #: ``output``
    drive: Path | None = None
    #: the output folder as the game names it (``me\\mymap``); default: ``output`` below ``drive``
    game_path: str | None = None
    #: folder the tiles are written to; default ``<output>\\data\\layers``
    layers_dir: Path | None = None
    #: path of the world file; default ``<output>\\<name>.wrp``
    wrp_file: Path | None = None
    #: ``"1WZD"`` or ``"8WVR"``
    wrp_format: str = "1WZD"
    templates_dir: Path | None = None
    object_layers: list[ObjectLayer] = field(default_factory=list)
    #: the file this was loaded from
    path: Path | None = None

    # ------------------------------------------------------------------ loading

    @classmethod
    def load(cls, path=DEFAULT_FILE) -> "Project":
        path = Path(path)
        if path.is_dir():
            path = path / DEFAULT_FILE
        try:
            with open(path, "rb") as f:
                data = tomllib.load(f)
        except tomllib.TOMLDecodeError as e:
            raise ProjectError(f"{path}: {e}") from None
        path = Path(os.path.abspath(path))
        return cls.from_dict(data, base=path.parent, path=path)

    @classmethod
    def from_dict(cls, data: dict, base=".", path=None) -> "Project":
        base = Path(base)
        for section, value in data.items():
            if section not in _KNOWN:
                raise ProjectError(f"unknown section [{section}]")
            if not isinstance(value, dict):
                raise ProjectError(f"[{section}] must be a table")
            extra = set(value) - _KNOWN[section]
            if extra:
                raise ProjectError(f"[{section}]: unknown key {sorted(extra)[0]!r}")

        def need(section, key):
            try:
                return data[section][key]
            except KeyError:
                raise ProjectError(f"[{section}] {key} is required") from None

        def file(section, key):
            v = data.get(section, {}).get(key)
            return Path(os.path.abspath(base / v)) if v else None

        frame, imagery = data.get("mapframe", {}), data.get("imagery", {})
        objects, wrp = data.get("objects", {}), data.get("wrp", {})
        layers = []
        for i, entry in enumerate(objects.get("layer", [])):
            extra = set(entry) - {"name", "file", "hidden"}
            if extra:
                raise ProjectError(f"[[objects.layer]] {i + 1}: unknown key {sorted(extra)[0]!r}")
            if "file" not in entry:
                raise ProjectError(f"[[objects.layer]] {i + 1}: file is required")
            f = Path(os.path.abspath(base / entry["file"]))
            layers.append(ObjectLayer(str(entry.get("name", f.stem)), f, bool(entry.get("hidden", False))))
        if str(imagery.get("format", "paa")).lower() not in ("png", "paa", "both"):
            raise ProjectError(f'[imagery] format must be "png", "paa" or "both", not {imagery["format"]!r}')
        fmt = str(wrp.get("format", "1WZD"))
        if fmt not in ("1WZD", "8WVR"):
            raise ProjectError(f'[wrp] format must be "1WZD" or "8WVR", not {fmt!r}')
        return cls(
            name=str(need("mapframe", "name")), output=Path(os.path.abspath(base / need("mapframe", "output"))),
            grid_size=int(need("terrain", "grid_size")), cell_size=float(need("terrain", "cell_size")),
            easting=float(frame.get("easting", 200000.0)), northing=float(frame.get("northing", 0.0)),
            heightfield=file("terrain", "heightfield"), satellite=file("imagery", "satellite"),
            mask=file("imagery", "mask"), normal=file("imagery", "normal"),
            layers_cfg=file("imagery", "layers_cfg"),
            imagery_width=int(imagery["width"]) if "width" in imagery else None,
            sat_grid_cell_size=int(imagery["sat_grid_cell_size"]) if "sat_grid_cell_size" in imagery else None,
            tile_size=int(imagery.get("tile_size", 512)), overlap=int(imagery.get("overlap", 16)),
            texture_layer_cells=int(imagery.get("texture_layer_cells", 1)),
            max_materials=int(imagery.get("max_materials", 6)),
            normal_suffix=str(imagery.get("normal_suffix", "")),
            image_format=str(imagery.get("format", "paa")).lower(),
            drive=file("mapframe", "drive"),
            game_path=str(frame["game_path"]).replace("/", "\\").strip("\\") if frame.get("game_path") else None,
            layers_dir=file("imagery", "output"),
            wrp_file=file("wrp", "file"), wrp_format=fmt, templates_dir=file("objects", "templates"),
            object_layers=layers, path=Path(path) if path else None)

    # ------------------------------------------------------------------ derived values

    @property
    def terrain_size(self) -> float:
        """Edge length of the map frame in metres."""
        return self.grid_size * self.cell_size

    @property
    def wrp_path(self) -> Path:
        return self.wrp_file or self.output / f"{self.name}.wrp"

    def sampler(self) -> _layers.DialogSampler | None:
        """The tile numbers that follow from ``tile_size`` and ``overlap`` (``None`` when
        ``sat_grid_cell_size`` is given directly or no image tells the resolution)."""
        if self.sat_grid_cell_size is not None:
            return None
        width = self.imagery_width
        if width is None:
            image = self.satellite or self.mask
            if image is None:
                return None
            width = _image_width(image)
        return _layers.dialog_sampler(self.tile_size, self.overlap, self.terrain_size / width, self.cell_size,
                                      self.texture_layer_cells, self.terrain_size)

    def layer_settings(self) -> _layers.LayerSettings:
        sat_grid = self.sat_grid_cell_size
        if sat_grid is None:
            s = self.sampler()
            if s is None:
                raise ProjectError("[imagery] needs sat_grid_cell_size, or tile_size and an image")
            sat_grid = s.sat_grid_cell_size
        settings = _layers.LayerSettings.from_values(
            self.grid_size, self.cell_size, sat_grid, texture_layer_cells=self.texture_layer_cells,
            max_materials=self.max_materials, frame_size=self.terrain_size, imagery_width=self.imagery_width,
            output_root=self.output, out_dir=self.layers_dir, root=self.drive, normal_suffix=self.normal_suffix)
        if self.game_path is not None and self.layers_dir is None:
            settings.layers_prefix = self.game_path + "\\data\\layers"
        else:
            # the tiles are named by their place below the drive when that is where they are
            try:
                rel = PureWindowsPath(str(settings.out_dir)).relative_to(PureWindowsPath(str(settings.root)))
            except ValueError:
                pass
            else:
                settings.layers_prefix = "\\".join(rel.parts)
        return settings

    # ------------------------------------------------------------------ building

    def build_layers(self, **options) -> _layers.LayersResult:
        """Write satellite tiles, mask tiles and tile materials; returns the material grid.

        Keywords go to :func:`terrainbuilder.layers.generate_layers` (``tiles``, ``write_png``,
        ``clean``, ``progress``, ``workers`` ...).
        """
        if self.layers_cfg is None:
            raise ProjectError("[imagery] layers_cfg is required to generate layers")
        if self.normal is not None:
            options.setdefault("normal", self.normal)
        options.setdefault("image_format", self.image_format)
        return _layers.generate_layers(self.layer_settings(), self.satellite, self.mask, self.layers_cfg,
                                       **options)

    def heights(self) -> np.ndarray:
        """Terrain heights, row 0 = south."""
        if self.heightfield is None:
            raise ProjectError("[terrain] heightfield is required")
        if self.heightfield.suffix.lower() != ".asc":
            raise ProjectError(f"{self.heightfield}: only .asc height files are read")
        heights = read_asc(self.heightfield).heights
        if heights.shape != (self.grid_size, self.grid_size):
            raise ProjectError(f"{self.heightfield}: {heights.shape[1]} x {heights.shape[0]} samples, "
                               f"[terrain] grid_size is {self.grid_size}")
        return heights

    def templates(self) -> dict[str, Template]:
        return read_template_libs(self.templates_dir) if self.templates_dir else {}

    def objects(self, templates: dict[str, Template] | None = None):
        """``(layers, templates, missing)``: the layers as :func:`terrainbuilder.export.export_wrp`
        takes them, the list of templates their records index, and the names no template
        library has with their object counts (those objects are left out of the world file).

        A name that ends with ``.p3d`` and is in no library is a model path: what its placement
        needs is read from the model (see :mod:`terrainbuilder.models`)."""
        library = self.templates() if templates is None else templates
        drive = self.drive or Path(PureWindowsPath(str(self.output)).anchor or ".")
        models = ModelReader(drive, self.cache_dir / "models.json")
        used: list[Template] = []
        index: dict[str, int] = {}
        missing: dict[str, int] = {}
        layers = []
        for number, layer in enumerate(self.object_layers):
            src = read_objects(layer.file)
            local = np.empty(len(src.names), dtype=np.int32)
            for i, name in enumerate(src.names):
                key = name.lower()
                if key not in index:
                    t = library.get(key)
                    if t is None and is_model_path(name):
                        try:
                            t = models.template(name)
                        except ModelError as e:
                            raise ProjectError(f"{layer.file}: {e}") from None
                    if t is None:
                        index[key] = -1
                    else:
                        index[key] = len(used)
                        used.append(t)
                local[i] = index[key]
            records = np.zeros(len(src), dtype=OBJECT_RECORD_DTYPE)
            records["x"], records["y"] = src.x, src.y
            records["yaw"], records["pitch"], records["roll"] = src.yaw, src.pitch, src.roll
            records["scale"], records["rel_height"] = src.scale, src.height
            records["id"] = np.arange(len(src), dtype=np.uint32)
            records["template"] = local[src.name_index]
            for i in np.flatnonzero(local < 0):
                missing[src.names[i]] = missing.get(src.names[i], 0) + int((src.name_index == i).sum())
            layers.append((number, layer.hidden, records))
        models.save()
        return layers, used, missing

    def export_wrp(self, path=None, *, layers: _layers.LayersResult | None = None, **options) -> dict:
        """Write the world file.

        ``layers`` is the result of :meth:`build_layers`; without it the materials are worked
        out again (tile materials are rewritten, images are not).  Other keywords go to
        :func:`terrainbuilder.export.export_wrp`.  Returns its result plus ``"path"`` and
        ``"missing"`` (names without a template, with their object counts).
        """
        if layers is None:
            layers = self.build_layers(write_png=False)
        path = Path(path) if path is not None else self.wrp_path
        object_layers, templates, missing = self.objects()
        path.parent.mkdir(parents=True, exist_ok=True)
        out = _export.export_wrp(
            path, heights=self.heights(), cell_size=self.cell_size, frame_left=self.easting,
            frame_bottom=self.northing, material_index=layers.material_index, materials=layers.materials,
            texture_cell_size=self.cell_size * self.texture_layer_cells, layers=object_layers,
            templates=templates, magic=self.wrp_format.encode("ascii"), centred=True, **options)
        out["path"] = os.fspath(path)
        out["missing"] = missing
        return out

    # ------------------------------------------------------------------ targets and cache

    @property
    def cache_dir(self) -> Path:
        return (self.path.parent if self.path else self.output) / ".terrainbuilder"

    def _inputs(self, target: str, settings) -> tuple[dict, list[Path]]:
        """The settings and files a target's output depends on."""
        values = {"format": _CACHE_FORMAT, "target": target, "out": str(settings.out_dir).lower(),
                  "images": self.image_format,
                  "settings": (settings.grid_size, settings.cell_size, settings.sat_grid_cell_size,
                               settings.texture_layer_cells, settings.max_materials, settings.frame_size,
                               settings.imagery_width, settings.layers_prefix, settings.normal_suffix)}
        if target == "satellite":
            return values, [f for f in (self.satellite, self.normal) if f is not None]
        files = [self.mask, self.layers_cfg]
        resolve = _layers._default_resolver(settings.root)
        layer_set = _layers.read_layer_set(self.layers_cfg, resolve)
        files += [Path(resolve(layer.material)) for layer in layer_set.layers]
        if layer_set.legend:
            files.append(_layers._legend_file(resolve(layer_set.legend)))
        values["normal"] = self.normal is not None
        return values, files

    def build_satellite(self, *, cache: bool = True, **options) -> dict:
        """Write the satellite tiles (and normal-map tiles).  Returns ``{"files", "cached"}``."""
        if self.satellite is None:
            raise ProjectError("[imagery] satellite is required for the satellite tiles")
        settings = self.layer_settings()
        store = Cache(self.cache_dir)
        key = make_key(*self._inputs("satellite", settings))
        if cache and options.get("tiles") is None:
            hit = store.load("satellite", key)
            if hit is not None:
                return {"files": len(hit[0]), "cached": True}
        store.drop("satellite")
        if self.normal is not None:
            options.setdefault("normal", self.normal)
        options.setdefault("image_format", self.image_format)
        result = _layers.generate_layers(settings, self.satellite, None, self.layers_cfg, **options)
        if options.get("tiles") is None:
            store.store("satellite", key, result.files)
        return {"files": len(result.files), "cached": False}

    def build_layermask(self, *, cache: bool = True, **options) -> dict:
        """Write the surface-mask tiles and tile materials.  Returns ``{"files", "materials",
        "cached", "layers"}``; ``layers`` holds the material grid for :meth:`export_wrp`."""
        if self.mask is None or self.layers_cfg is None:
            raise ProjectError("[imagery] mask and layers_cfg are required for the mask tiles")
        settings = self.layer_settings()
        store = Cache(self.cache_dir)
        key = make_key(*self._inputs("layermask", settings))
        whole = options.get("tiles") is None and options.get("write_png", True)
        if cache and whole:
            hit = store.load("layermask", key)
            if hit is not None:
                files, data, arrays = hit
                layers = _layers.LayersResult(arrays["material_index"], list(data["materials"]), files)
                return {"files": len(files), "materials": len(layers.materials) - 1, "cached": True,
                        "layers": layers}
        if whole:
            store.drop("layermask")
        options.setdefault("image_format", self.image_format)
        layers = _layers.generate_layers(settings, None, self.mask, self.layers_cfg, **options)
        if whole:
            store.store("layermask", key, layers.files, {"materials": layers.materials},
                        {"material_index": layers.material_index})
        return {"files": len(layers.files), "materials": len(layers.materials) - 1, "cached": False,
                "layers": layers}

    def build(self, targets=None, *, cache: bool = True, progress=None, clean: bool = False,
              workers: int | None = None) -> dict:
        """Make ``targets`` (names of :data:`TARGETS`; all of them by default), in that order.

        The satellite and layermask steps are skipped when their sources, settings and files
        are unchanged since they were last made; ``cache=False`` makes them again.  The world
        file needs the material grid of the layermask step: it comes from that step when it
        runs or is unchanged, otherwise it is worked out without writing mask images.

        Returns a dict with one entry per target made.
        """
        targets = list(TARGETS) if not targets else list(targets)
        for t in targets:
            if t not in TARGETS:
                raise ProjectError(f"unknown target {t!r}: choose from {', '.join(TARGETS)}")
        options = {"progress": progress, "workers": workers}
        out: dict = {}
        layers = None
        if "satellite" in targets:
            out["satellite"] = self.build_satellite(cache=cache, clean=clean, **options)
        if "layermask" in targets:
            made = self.build_layermask(cache=cache, clean=clean, **options)
            layers = made.pop("layers")
            out["layermask"] = made
        if "wrp" in targets:
            if layers is None:
                hit = None
                if cache:
                    hit = Cache(self.cache_dir).load(
                        "layermask", make_key(*self._inputs("layermask", self.layer_settings())))
                if hit is not None:
                    layers = _layers.LayersResult(hit[2]["material_index"], list(hit[1]["materials"]), hit[0])
                else:
                    layers = self.build_layermask(cache=False, write_png=False, **options)["layers"]
            out["wrp"] = self.export_wrp(layers=layers)
        return out

<div align="center">

<img alt="terrainbuilder" src="https://raw.githubusercontent.com/yuvalino/terrainbuilder/main/rsc/logo.png" width="96" height="96" />

# terrainbuilder

**Build a Bohemia terrain from plain files, without opening Terrain Builder.**

Satellite tiles, surface-mask tiles, tile materials and the world file, from a heightfield,
two images, a `layers.cfg`, object lists and one `terrainbuilder.toml`.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/yuvalino/terrainbuilder/blob/main/LICENSE)

[bisbox](https://github.com/yuvalino/bisbox) ·
[paa](https://github.com/yuvalino/paa) ·
[buldozer](https://github.com/yuvalino/buldozer)

</div>

A terrain is described by text and image files you can keep in git. `terrainbuilder` does the two
steps that otherwise need the editor: **generate layers** and **export WRP**. What it writes is
what Terrain Builder writes for the same input: the tile images and tile materials are the same
bytes, and the world file has the same layout and numbers.

```
pip install terrainbuilder
```

Python 3.11 or later; it needs numpy, [paa](https://github.com/yuvalino/paa) and
[bisbox](https://github.com/yuvalino/bisbox).

## Use

```
terrainbuilder build                 # everything
terrainbuilder build wrp             # only the world file
terrainbuilder build satellite       # only the satellite tiles
terrainbuilder build satellite layermask
terrainbuilder info                  # the values the build will use
```

| Target | What it makes |
|---|---|
| `satellite` | `S_*` satellite tiles (and `N_*` when there is a normal map), as `.png` or `.paa` |
| `layermask` | `M_*` surface-mask tiles and `P_*.rvmat` tile materials |
| `wrp` | `<name>.wrp`: heights, the material of every cell, the objects |

Without a target all three are made, in that order.

| Option | Meaning |
|---|---|
| `-p`, `--project PATH` | The project file or its folder (default: `terrainbuilder.toml` in the current folder) |
| `--no-cache` | Make the satellite and layermask steps again even when nothing changed |
| `--clean` | Delete the tiles' old `.png`, `.paa` and `.rvmat` files first |
| `--workers N` | Number of threads; the result does not depend on it |
| `-q`, `--quiet` | No progress counter |

### Unchanged steps are skipped

The `satellite` and `layermask` steps remember what they were made from, in a `.terrainbuilder`
folder next to the project file (add it to `.gitignore`). A step is skipped when all of this
still holds:

- its source files have the same contents: the image, and for `layermask` also `layers.cfg`,
  the surface materials it names and the legend picture;
- the settings that shape its output are the same;
- every file it wrote is still there, unmodified.

Otherwise the whole step is made again. The world file is always written; it takes its material
grid from the `layermask` step when that is unchanged, and otherwise works it out without
writing mask images.

From Python:

```python
from terrainbuilder import Project

project = Project.load("terrainbuilder.toml")
project.build()                        # everything; unchanged steps are skipped
project.build(["wrp"])                 # only the world file
project.build(cache=False)             # everything again
```

The steps are also available on plain arrays: `terrainbuilder.layers.generate_layers` and
`terrainbuilder.export.export_wrp`.

## terrainbuilder.toml

Paths are relative to the file's folder.

```toml
[mapframe]
name = "mymap"                  # the world file is <name>.wrp
output = "P:/me/mymap"          # where it goes; the tiles go to data/layers below it
easting = 200000.0              # project coordinates of the left edge
northing = 0.0                  # ... and of the bottom edge

[terrain]
grid_size = 1024                # height samples per side
cell_size = 10.0                # metres between samples
heightfield = "source/heightfield.asc"

[imagery]
satellite = "source/satellite.png"
mask = "source/layermask.png"
layers_cfg = "source/layers.cfg"
tile_size = 512                 # pixels
overlap = 16                    # pixels wanted; the actual overlap follows from the tile grid

[objects]
templates = "source/TemplateLibs"

[[objects.layer]]
name = "trees"
file = "source/objects/trees.txt"

[[objects.layer]]
name = "buildings"
file = "source/objects/buildings.txt"
```

| Key | Default | Meaning |
|---|---|---|
| `[mapframe] name` | required | Name of the map frame and of the world file |
| `[mapframe] output` | required | Output folder |
| `[mapframe] drive` | drive of `output` | Folder that game paths are below (the work drive); the surface materials named by `layers.cfg` are looked up here |
| `[mapframe] game_path` | `output` below `drive` | The output folder as the game names it (`me\mymap`), for building somewhere else than its final place |
| `[mapframe] easting`, `northing` | 200000, 0 | Project coordinates of the map frame's left and bottom edge; object positions are measured from here |
| `[terrain] grid_size` | required | Height samples per side |
| `[terrain] cell_size` | required | Metres between samples |
| `[terrain] heightfield` | | ESRI ASCII grid (`.asc`) with `grid_size` x `grid_size` samples |
| `[imagery] satellite` | | Satellite image, `.png` or `.bmp` (24 or 32 bit, uncompressed), square |
| `[imagery] mask` | | Surface-mask image, same formats |
| `[imagery] normal` | | Optional satellite normal map |
| `[imagery] layers_cfg` | | The surfaces: `class Layers` and `class Legend` |
| `[imagery] width` | the images' width | Width in pixels the images must have |
| `[imagery] tile_size`, `overlap` | 512, 16 | Tile size and wanted overlap in pixels, as in the map frame's Samplers page |
| `[imagery] sat_grid_cell_size` | from the two above | Terrain cells per tile without overlap, to set the tile grid directly |
| `[imagery] texture_layer_cells` | 1 | Size of one material cell in terrain cells |
| `[imagery] max_materials` | 6 | Surfaces per tile: 4, 5 or 6 |
| `[imagery] normal_suffix` | `nohq` | Suffix of normal-map tiles |
| `[imagery] output` | `<output>/data/layers` | Folder of the tiles |
| `[imagery] format` | `paa` | How tiles are written: `paa` (textures, ready for the game), `png` or `both` |
| `[objects] templates` | | Folder of template libraries (`.tml`) |
| `[[objects.layer]] file` | required | An object list |
| `[[objects.layer]] name` | the file's name | Name of the layer |
| `[[objects.layer]] hidden` | false | A hidden layer keeps its number but is not exported |
| `[wrp] file` | `<output>/<name>.wrp` | Path of the world file |
| `[wrp] format` | `1WZD` | `1WZD` (DayZ) or `8WVR` |

## Tiles as textures

The satellite and mask tiles are written as `.paa` textures, with the
[paa](https://github.com/yuvalino/paa) package. They are the same files the game's own converter
makes from `.png` tiles, so nothing else has to convert them.

`format = "png"` in `[imagery]` writes plain pictures instead, and `"both"` writes the two. The
tile materials name the tiles as `.paa`; with `"png"` or `"both"` they name the `.png` files, as
Terrain Builder writes them, and the packer turns those names into `.paa`.

## Sources

**Object lists** are text files with one object per line:

```
"template name";easting;northing;yaw;pitch;roll;scale;height;
```

Angles are degrees, `height` is metres above the terrain. The position is the one Terrain
Builder shows and exports for an object: the model's bounding centre when its template has
AutoCenter, its origin otherwise. Layers are numbered in the order they are listed, and objects
in the order of their lines; both numbers make up the object id in the world file.

A line can also name a model itself, by its game path:

```
"dz\rocks\rock_apart1.p3d";easting;northing;yaw;pitch;roll;scale;height;
```

Then no template is needed: what the placement needs is read from the model. This works for
binarised models, which state their bounding centre; an unbinarised model still needs a template.
Both ways place a model at exactly the same spot, and a file can mix them.

**Template libraries** map a template name to its model and carry the model's bounding centre,
AutoCenter flag and scale. An object whose name no library has is left out, and `wrp` lists such
names.

**layers.cfg** names each surface's material and its colour in the mask image, and a legend
picture. A legend named as `.paa` is read from the `.png` or `.bmp` of the same name.

## What is not here

- No project files: nothing reads or writes `.tv4p`, `.tv4l` and the like.
- No editing: this builds from sources, it does not place objects or shape terrain.
- Images of another width than the map frame expects are not resampled.
- Heights are read from `.asc` only.

Parts no sample terrain exercises (4- and 5-surface modes, normal-map tiles, a texture layer
larger than one terrain cell) follow the same rules but are not checked against real output.

## Tests

```
pip install -e .[dev]
pytest
```

Tests marked `data` compare against a sample terrain on the work drive and are skipped without it.

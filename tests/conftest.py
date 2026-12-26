import os
from pathlib import Path
from types import SimpleNamespace

from terrainbuilder import wrp


def read_world(source):
    """A world file as an object with the attributes the tests use."""
    d = wrp.read_8wvr(os.fspath(source) if isinstance(source, Path) else source)
    tex_y, tex_x = d["material_index"].shape
    ter_y, ter_x = d["heights"].shape
    meta = {"format": d["format"], "texture_grid": (tex_x, tex_y), "texture_cell_size": d["texture_cell_size"],
            "trailing_bytes": d["trailing_bytes"], "terminator": d["terminator"],
            "terminator_pad": d["terminator"][48:52]}
    if d["format"] == "1WZD":
        meta["object_extra"] = d["object_extra"]
    return SimpleNamespace(heights=d["heights"], material_index=d["material_index"], materials=d["materials"],
                           models=d["models"], objects=d["objects"], cell_size=d["cell_size"],
                           grid_size=(ter_x, ter_y), meta=meta, positions=d["objects"]["transform"][:, 3, :])

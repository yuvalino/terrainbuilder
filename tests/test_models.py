import struct
from pathlib import Path

import numpy as np
import pytest

from terrainbuilder import Project, ProjectError, models
from terrainbuilder.layers import LayersResult

from conftest import read_world

#: a small made-up model, binarised by DayZ's own tool (from bisbox's tests); its bounding centre is 0, 0, 0
MODEL = Path(__file__).parent / "data" / "binarised.p3d"
CENTRE_AT = 120                       # where the header states it


def test_what_counts_as_a_model_path():
    assert models.is_model_path("dz\\rocks\\stone.p3d") and models.is_model_path(" A/B.P3D ")
    assert not models.is_model_path("stone") and not models.is_model_path("stone.p3d.bak")


def test_reader_reads_a_model_once(tmp_path, monkeypatch):
    calls = []

    def fake(path):
        calls.append(path)
        return (0.5, 1.0, -0.25)

    monkeypatch.setattr(models, "_read", fake)
    (tmp_path / "dz" / "rocks").mkdir(parents=True)
    model = tmp_path / "dz" / "rocks" / "stone.p3d"
    model.write_bytes(b"x")
    reader = models.ModelReader(tmp_path, tmp_path / "cache" / "models.json")
    t = reader.template("/DZ/rocks/stone.p3d")
    assert t.file == "DZ\\rocks\\stone.p3d" and t.bounding_center == (0.5, 1.0, -0.25) and t.auto_center
    reader.template("dz\\rocks\\stone.p3d")
    reader.save()
    again = models.ModelReader(tmp_path, tmp_path / "cache" / "models.json")
    again.template("dz\\rocks\\stone.p3d")
    assert len(calls) == 1
    model.write_bytes(b"changed")                       # a changed model is read again
    again.template("dz\\rocks\\stone.p3d")
    assert len(calls) == 2
    with pytest.raises(models.ModelError):
        reader.template("dz\\rocks\\nothing.p3d")


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "drive" / "dz").mkdir(parents=True)
    (tmp_path / "drive" / "dz" / "tree.p3d").write_bytes(b"x")
    t = tmp_path / "drive" / "t"
    t.mkdir()
    rows = " ".join(str(float(r * 4 + c)) for r in range(3, -1, -1) for c in range(4))
    (t / "h.asc").write_text(f"ncols 4\nnrows 4\nxllcorner 1000\nyllcorner 0\ncellsize 10\n{rows}\n")
    (t / "a.txt").write_text('"dz\\tree.p3d";1010.0;10.0;90.0;0.0;0.0;2.0;0.0;0;\n')
    (t / "terrainbuilder.toml").write_text("""
[mapframe]
name = "tiny"
output = "."
drive = ".."
easting = 1000.0

[terrain]
grid_size = 4
cell_size = 10.0
heightfield = "h.asc"

[imagery]
sat_grid_cell_size = 4

[[objects.layer]]
file = "a.txt"
""")
    return t


def test_objects_named_by_model_path(folder, monkeypatch):
    monkeypatch.setattr(models, "_read", lambda path: (0.0, 2.0, 0.0))
    p = Project.load(folder)
    layers, templates, missing = p.objects()
    assert missing == {} and [t.file for t in templates] == ["dz\\tree.p3d"]
    grid = LayersResult(np.ones((4, 4), np.uint16), ["", "t\\data\\layers\\P_000-000_L00.rvmat"], [])
    out = p.export_wrp(layers=grid)
    assert out["objects"] == 1 and out["missing"] == {}
    w = read_world(p.wrp_path)
    assert w.models == ["dz\\tree.p3d"]
    # placed by its bounding centre, 2 * 2.0 above the origin, as a template with that centre is
    assert w.objects["transform"][0][3].tolist() == [10.0, 5.0 + 4.0, 10.0]
    assert (p.cache_dir / "models.json").exists()


def test_a_model_that_cannot_be_placed_stops_the_build(folder, monkeypatch):
    def refuse(path):
        raise models.ModelError(f"{path}: an unbinarised model does not state its bounding centre")

    monkeypatch.setattr(models, "_read", refuse)
    with pytest.raises(ProjectError) as e:
        Project.load(folder).objects()
    assert "a.txt" in str(e.value) and "unbinarised" in str(e.value)


def test_bounding_centre_of_a_binarised_model(tmp_path):
    assert models._read(MODEL) == (0.0, 0.0, 0.0)
    data = bytearray(MODEL.read_bytes())
    struct.pack_into("<3f", data, CENTRE_AT, 1.23456789, -2.5, 0.25)
    path = tmp_path / "moved.p3d"
    path.write_bytes(data)
    assert models._read(path) == (1.234568, -2.5, 0.25)         # to six decimals, as template libraries
    path.write_bytes(b"not a model")
    with pytest.raises(models.ModelError, match="cannot read"):
        models._read(path)

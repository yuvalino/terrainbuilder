import numpy as np
import pytest

from terrainbuilder import Project, ProjectError
from terrainbuilder.cli import main
from terrainbuilder.layers import LayersResult

from conftest import read_world

TML = """<?xml version="1.0" ?>
<Library name="lib" shape="rectangle">
    <Template>
        <Name>Stone</Name>
        <File>dz\\rocks\\stone.p3d</File>
        <Scale>1.000000</Scale>
        <AutoCenter>0</AutoCenter>
        <BoundingCenter X="1.0" Y="2.0" Z="3.0" />
    </Template>
    <Template>
        <Name>tree</Name>
        <File>dz\\plants\\tree.p3d</File>
        <Scale>1.000000</Scale>
        <AutoCenter>1</AutoCenter>
        <BoundingCenter X="0.0" Y="2.0" Z="0.0" />
    </Template>
</Library>
"""


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "libs").mkdir()
    (tmp_path / "libs" / "lib.tml").write_text(TML)
    rows = " ".join(str(float(r * 4 + c)) for r in range(3, -1, -1) for c in range(4))
    (tmp_path / "h.asc").write_text(f"ncols 4\nnrows 4\nxllcorner 1000\nyllcorner 0\ncellsize 10\n{rows}\n")
    (tmp_path / "a.txt").write_text('"stone";1005.0;5.0;0.0;0.0;0.0;1.0;0.5;0;\n"nothing";1001.0;1.0;0;0;0;1;0;0;\n')
    (tmp_path / "b.txt").write_text('"TREE";1010.0;10.0;90.0;0.0;0.0;2.0;0.0;0;\n')
    (tmp_path / "terrainbuilder.toml").write_text("""
[mapframe]
name = "tiny"
output = "out/me/tiny"
game_path = "me/tiny"
easting = 1000.0

[terrain]
grid_size = 4
cell_size = 10.0
heightfield = "h.asc"

[imagery]
sat_grid_cell_size = 4

[objects]
templates = "libs"

[[objects.layer]]
file = "a.txt"

[[objects.layer]]
name = "trees"
file = "b.txt"
""")
    return tmp_path


def test_load_and_derived_values(folder):
    p = Project.load(folder)
    assert p.name == "tiny" and p.grid_size == 4 and p.terrain_size == 40.0
    assert p.output == folder / "out" / "me" / "tiny"
    assert p.wrp_path == p.output / "tiny.wrp" and p.wrp_format == "1WZD"
    assert [(l.name, l.file.name, l.hidden) for l in p.object_layers] == [("a", "a.txt", False), ("trees", "b.txt", False)]
    s = p.layer_settings()
    assert s.sat_grid_cell_size == 4 and s.layers_prefix == "me\\tiny\\data\\layers"
    assert p.sampler() is None
    assert p.heights()[0, 0] == 0.0 and p.heights()[3, 3] == 15.0


def test_dialog_numbers_from_tile_size():
    p = Project.from_dict({"mapframe": {"name": "m", "output": "o"}, "terrain": {"grid_size": 1024, "cell_size": 10.0},
                           "imagery": {"width": 10240, "tile_size": 512, "overlap": 16}})
    d = p.sampler()
    assert (d.sat_grid_cell_size, d.overlap, d.tiles_per_row) == (48, 32, 22)
    assert p.layer_settings().sat_grid_cell_size == 48


@pytest.mark.parametrize("data, text", [
    ({"terrain": {"grid_size": 4, "cell_size": 1.0}}, "[mapframe] name is required"),
    ({"mapframe": {"name": "m", "output": "o"}, "terrain": {"grid_size": 4}}, "[terrain] cell_size is required"),
    ({"mapframe": {"name": "m", "output": "o", "nme": 1}, "terrain": {}}, "[mapframe]: unknown key 'nme'"),
    ({"mapframes": {}}, "unknown section [mapframes]"),
    ({"mapframe": {"name": "m", "output": "o"}, "terrain": {"grid_size": 4, "cell_size": 1.0},
      "wrp": {"format": "OPRW"}}, "[wrp] format"),
    ({"mapframe": {"name": "m", "output": "o"}, "terrain": {"grid_size": 4, "cell_size": 1.0},
      "objects": {"layer": [{"name": "x"}]}}, "file is required"),
])
def test_bad_files(data, text):
    with pytest.raises(ProjectError) as e:
        Project.from_dict(data)
    assert text in str(e.value)


def test_objects_and_world_file(folder):
    p = Project.load(folder / "terrainbuilder.toml")
    layers, templates, missing = p.objects()
    assert [t.name for t in templates] == ["Stone", "tree"] and missing == {"nothing": 1}
    assert [n for n, _, _ in layers] == [0, 1]
    assert layers[0][2]["template"].tolist() == [0, -1] and layers[0][2]["id"].tolist() == [0, 1]

    grid = LayersResult(np.ones((4, 4), np.uint16), ["", "me\\tiny\\data\\layers\\P_000-000_L00.rvmat"], [])
    out = p.export_wrp(layers=grid)
    assert out["objects"] == 2 and out["skipped"] == 1 and out["missing"] == {"nothing": 1}
    w = read_world(p.wrp_path)
    assert w.meta["format"] == "1WZD" and w.cell_size == 10.0 and w.grid_size == (4, 4)
    assert w.models == ["dz\\rocks\\stone.p3d", "dz\\plants\\tree.p3d"]
    assert [hex(i) for i in w.objects["id"].tolist()] == ["0x1000000", "0x2000000"]
    stone, tree = w.objects["transform"]
    # the stone: position as listed, on the terrain (heights are 4*row + col) plus its 0.5
    assert stone[3].tolist() == [5.0, 0.5 + 0.5 + 2.0, 5.0]
    # the tree: listed by its bounding centre, which is 2 * 2.0 above its origin
    assert tree[3].tolist() == [10.0, 5.0 + 4.0, 10.0]
    assert np.allclose(tree[:3], [[0, 0, -2], [0, 2, 0], [2, 0, 0]], atol=1e-6)


def test_command_line(folder, capsys):
    assert main(["info", "-p", str(folder)]) == 0
    out = capsys.readouterr().out
    assert "tiny" in out and "4 x 4 samples" in out and "trees" in out
    assert main(["info", "-p", str(folder / "missing")]) == 1
    assert "terrainbuilder:" in capsys.readouterr().err

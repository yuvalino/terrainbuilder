import numpy as np
import pytest

from terrainbuilder import TARGETS, Project, ProjectError, png
from terrainbuilder.cli import main

from conftest import read_world
from test_layers import LAYERS_CFG, RVMAT


@pytest.fixture
def folder(tmp_path):
    """An 8 x 8 cell terrain with 2 x 2 tiles, all sources as files, built below ``drive``."""
    t = tmp_path / "drive" / "t"
    t.mkdir(parents=True)
    for n in ("sand", "grass", "rock"):
        (t / f"{n}.rvmat").write_text(RVMAT % (n, n))
    (t / "layers.cfg").write_text(LAYERS_CFG)
    legend = np.zeros((2, 8, 3), np.uint8)
    legend[:, 0:2] = (255, 255, 0)
    legend[:, 2:4] = (0, 255, 0)
    legend[:, 4:6] = (128, 128, 128)
    legend[:, 6:8] = (255, 0, 0)
    png.write_png(t / "legend.png", legend)
    mask = np.zeros((32, 32, 3), np.uint8)
    mask[:] = (255, 255, 0)
    mask[:16, 16:] = (0, 255, 0)
    mask[8:16, 24:] = (255, 0, 0)
    png.write_png(t / "mask.png", mask)
    png.write_png(t / "sat.png", np.random.default_rng(5).integers(0, 256, (32, 32, 3), dtype=np.uint8))
    rows = " ".join("1.0" for _ in range(64))
    (t / "h.asc").write_text(f"ncols 8\nnrows 8\nxllcorner 0\nyllcorner 0\ncellsize 1\n{rows}\n")
    (t / "terrainbuilder.toml").write_text("""
[mapframe]
name = "tiny"
output = "."
drive = ".."
easting = 0.0

[terrain]
grid_size = 8
cell_size = 1.0
heightfield = "h.asc"

[imagery]
satellite = "sat.png"
mask = "mask.png"
layers_cfg = "layers.cfg"
sat_grid_cell_size = 4
format = "png"
""")
    return t


def _names(folder, pattern):
    return sorted(p.name for p in (folder / "data" / "layers").glob(pattern))


def test_build_everything_then_nothing(folder):
    p = Project.load(folder)
    assert p.layer_settings().layers_prefix == "t\\data\\layers"
    out = p.build()
    assert list(out) == list(TARGETS)
    assert out["satellite"] == {"files": 4, "cached": False}
    assert out["layermask"]["cached"] is False and out["layermask"]["materials"] == 5
    assert len(_names(folder, "S_*.png")) == 4 and len(_names(folder, "M_*.png")) == 4
    assert len(_names(folder, "P_*.rvmat")) == 5
    first = read_world(p.wrp_path)
    assert first.materials[1:] == ["t\\data\\layers\\" + n for n in _names(folder, "P_*.rvmat")]
    assert first.material_index.min() >= 1

    again = p.build()
    assert again["satellite"] == {"files": 4, "cached": True}
    assert again["layermask"] == {"files": 9, "materials": 5, "cached": True}
    second = read_world(p.wrp_path)
    assert np.array_equal(second.material_index, first.material_index) and second.materials == first.materials

    assert p.build(cache=False)["satellite"]["cached"] is False


def test_single_targets(folder):
    p = Project.load(folder)
    assert list(p.build(["satellite"])) == ["satellite"]
    assert _names(folder, "M_*.png") == [] and not p.wrp_path.exists()
    assert list(p.build(["layermask"])) == ["layermask"]
    assert len(_names(folder, "S_*.png")) == 4 and len(_names(folder, "M_*.png")) == 4
    with pytest.raises(ProjectError):
        p.build(["layers"])


def test_wrp_alone_writes_no_images(folder):
    p = Project.load(folder)
    out = p.build(["wrp"])
    assert list(out) == ["wrp"] and p.wrp_path.exists()
    assert _names(folder, "*.png") == [] and len(_names(folder, "P_*.rvmat")) == 5
    assert not (p.cache_dir / "layermask.json").exists()
    assert read_world(p.wrp_path).material_index.min() >= 1


def test_what_makes_a_step_run_again(folder):
    p = Project.load(folder)
    p.build(["satellite", "layermask"])

    def state():
        out = Project.load(folder).build(["satellite", "layermask"])
        return out["satellite"]["cached"], out["layermask"]["cached"]

    assert state() == (True, True)
    # an output file is gone
    (folder / "data" / "layers" / "M_000_000_lca.png").unlink()
    assert state() == (True, False)
    # an output file was changed
    (folder / "data" / "layers" / "S_001_001_lco.png").write_bytes(b"x")
    assert state() == (False, True)
    # a source changed: the mask, then a surface material
    mask = png.read_png(folder / "mask.png").copy()
    mask[0, 0] = (0, 255, 0)
    png.write_png(folder / "mask.png", mask)
    assert state() == (True, False)
    (folder / "rock.rvmat").write_text(RVMAT % ("rock", "stone"))
    assert state() == (True, False)
    # a setting changed
    toml = folder / "terrainbuilder.toml"
    toml.write_text(toml.read_text().replace('name = "tiny"', 'name = "tiny"\ngame_path = "x/y"'))
    assert state() == (False, False)
    assert state() == (True, True)


def test_command_line(folder, capsys):
    assert main(["build", "-p", str(folder), "-q"]) == 0
    out = capsys.readouterr().out
    assert "satellite   4 files (written)" in out and "layermask   9 files, 5 materials (written)" in out
    assert "wrp " in out and "0 objects" in out
    assert main(["build", "satellite", "layermask", "-p", str(folder), "-q"]) == 0
    out = capsys.readouterr().out
    assert out.count("unchanged, skipped") == 2 and "wrp" not in out
    assert main(["build", "satellite", "--no-cache", "-p", str(folder), "-q"]) == 0
    assert "satellite   4 files (written)" in capsys.readouterr().out
    assert main(["build", "layers", "-p", str(folder)]) == 1
    assert "unknown target 'layers'" in capsys.readouterr().err


def test_tiles_as_textures(folder):
    import paa
    toml = folder / "terrainbuilder.toml"
    toml.write_text(toml.read_text().replace('format = "png"\n', ""))        # the default
    assert Project.load(folder).image_format == "paa"
    p = Project.load(folder)
    out = p.build(["satellite", "layermask"])
    assert out["satellite"]["files"] == 4 and _names(folder, "*.png") == []
    assert len(_names(folder, "S_*_lco.paa")) == 4 and len(_names(folder, "M_*_lca.paa")) == 4
    sat = paa.read(folder / "data" / "layers" / "S_000_000_lco.paa")
    assert sat.format is paa.Format.DXT1 and sat.size == (16, 16)
    mask = paa.read(folder / "data" / "layers" / "M_001_000_lca.paa")
    assert mask.format is paa.Format.DXT5
    # the tile materials name the textures, and an unchanged step is skipped
    text = (folder / "data" / "layers" / _names(folder, "P_001-000*.rvmat")[0]).read_bytes()
    assert b"m_001_000_lca.paa" in text and b"s_001_000_lco.paa" in text and b".png" not in text
    assert Project.load(folder).build(["satellite", "layermask"])["satellite"]["cached"]
    toml.write_text(toml.read_text().replace("sat_grid_cell_size = 4", 'sat_grid_cell_size = 4\nformat = "both"'))
    assert not Project.load(folder).build(["satellite"])["satellite"]["cached"]
    assert len(_names(folder, "S_*.png")) == 4 and len(_names(folder, "S_*.paa")) == 4
    Project.load(folder).build(["layermask"])
    text = (folder / "data" / "layers" / _names(folder, "P_001-000*.rvmat")[0]).read_bytes()
    assert b"m_001_000_lca.png" in text                      # with both kinds: as Terrain Builder names them


def test_bad_image_format(folder):
    toml = folder / "terrainbuilder.toml"
    toml.write_text(toml.read_text().replace('format = "png"', 'format = "jpg"'))
    with pytest.raises(ProjectError):
        Project.load(folder)

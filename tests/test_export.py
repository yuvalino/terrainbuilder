import io
import math
import re
import struct
from pathlib import Path

import numpy as np
import pytest

from terrainbuilder import export as tx
from terrainbuilder import wrp
from terrainbuilder.wrp import OBJECT_DTYPE

from conftest import data_path, read_world

f32 = np.float32


def records(rows):
    """rows: (x, y, yaw, pitch, roll, scale, rel_height, id, flags, template)."""
    return np.array([tuple(r) for r in rows], dtype=tx.OBJECT_RECORD_DTYPE)


# --------------------------------------------------------------------------
# writer / reader
# --------------------------------------------------------------------------

def _world_parts():
    heights = np.arange(12, dtype=np.float32).reshape(3, 4)
    mat = (np.arange(6, dtype=np.uint16).reshape(2, 3) % 3)
    objs = np.zeros(3, dtype=OBJECT_DTYPE)
    objs["model"] = [0, 1, 0]
    objs["id"] = [0x01000005, 0x02000000, -2]
    objs["transform"] = np.arange(36, dtype=np.float32).reshape(3, 4, 3) / 7
    return heights, mat, ["", "a\\b.rvmat", "a\\c_n.rvmat"], objs, ["ca\\a.p3d", "dz\\rocks\\stone.p3d"]


@pytest.mark.parametrize("magic", [b"8WVR", b"1WZD"])
def test_write_read_round_trip(tmp_path, magic):
    heights, mat, materials, objs, models = _world_parts()
    p = tmp_path / "t.wrp"
    n = wrp.write_8wvr(p, heights=heights, material_index=mat, materials=materials, objects=objs, models=models,
                       texture_cell_size=20.0, magic=magic)
    data = p.read_bytes()
    assert n == len(data)
    w = read_world(p)
    assert w.meta["format"] == magic.decode()
    assert w.meta["texture_grid"] == (3, 2) and w.meta["texture_cell_size"] == 20.0
    assert w.grid_size == (4, 3)
    assert np.array_equal(w.heights, heights)
    assert np.array_equal(w.material_index, mat)
    assert w.materials == materials
    assert w.models == models
    assert w.objects.tobytes() == objs.tobytes()
    assert w.meta["trailing_bytes"] == 56
    # header: magic, material grid w/h, terrain w/h, cell size
    assert data[:24] == magic + struct.pack("<4If", 3, 2, 4, 3, 20.0)
    # material table: count, then (0, len, name) per name and a closing 0
    at = 24 + 4 * 12 + 2 * 6
    assert data[at:at + 4 + 8 + 9 + 8 + 11 + 4] == (struct.pack("<3I", 3, 0, 9) + b"a\\b.rvmat"
                                                    + struct.pack("<2I", 0, 11) + b"a\\c_n.rvmat" + b"\0\0\0\0")
    # writing what was read gives the same bytes
    b = io.BytesIO()
    wrp.write_8wvr(b, heights=w.heights, material_index=w.material_index, materials=w.materials, objects=w.objects,
                   models=w.models, texture_cell_size=w.meta["texture_cell_size"], magic=magic,
                   object_extra=w.meta.get("object_extra", 0), terminator=w.meta["terminator"])
    assert b.getvalue() == data


def test_record_and_terminator_bytes():
    heights, mat, materials, objs, models = _world_parts()
    out = {}
    for magic in (b"8WVR", b"1WZD"):
        b = io.BytesIO()
        wrp.write_8wvr(b, heights=heights, material_index=mat, materials=materials, objects=objs[:1], models=models,
                       texture_cell_size=20.0, magic=magic)
        out[magic] = b.getvalue()
    start = 24 + 48 + 12 + 4 + 8 + 9 + 8 + 11 + 4
    rec = objs["transform"][0].tobytes() + struct.pack("<II", 0x01000005, 8)
    term = bytes.fromhex("887fc87f") * 12 + bytes(8)
    assert out[b"8WVR"][start:] == rec + b"ca\\a.p3d" + term
    assert out[b"1WZD"][start:] == rec + bytes(4) + b"ca\\a.p3d" + term
    assert len(term) == 56

    # the undefined bytes can be set, per file or per object
    b = io.BytesIO()
    wrp.write_8wvr(b, heights=heights, material_index=mat, materials=materials, objects=objs, models=models,
                   texture_cell_size=20.0, object_extra=np.array([0x005FF500, 0x005FF501, 7], np.uint32),
                   terminator_pad=bytes.fromhex("e0890401"))
    data = b.getvalue()
    assert data[-56:] == bytes.fromhex("887fc87f") * 12 + bytes.fromhex("e0890401") + bytes(4)
    w = read_world(data)
    assert w.meta["object_extra"].tolist() == [0x005FF500, 0x005FF501, 7]
    assert w.meta["terminator_pad"] == bytes.fromhex("e0890401")
    assert w.meta["terminator"] == data[-56:]
    assert w.objects["id"].tolist() == [0x01000005, 0x02000000, -2]
    at = start + 60 + 8
    assert data[at + 56:at + 60] == bytes.fromhex("01f55f00") and data[at + 60:at + 78] == b"dz\\rocks\\stone.p3d"


def test_writer_without_objects_and_bad_input(tmp_path):
    h = np.zeros((2, 2), np.float32)
    b = io.BytesIO()
    wrp.write_8wvr(b, heights=h, material_index=np.zeros((1, 1), np.uint16), materials=[""], objects=None,
                   texture_cell_size=5.0)
    w = read_world(b.getvalue())
    assert len(w.objects) == 0 and w.materials == [""] and w.meta["trailing_bytes"] == 56
    assert w.meta["object_extra"].size == 0
    with pytest.raises(wrp.WrpError):
        wrp.write_8wvr(b, heights=h, material_index=h, materials=[], objects=None, texture_cell_size=1, magic=b"OPRW")


# --------------------------------------------------------------------------
# matrices
# --------------------------------------------------------------------------

TEMPLATES = [
    tx.ExportTemplate("plain", "a\\plain.p3d", (1.0, 2.0, 3.0), False, 1.0),
    tx.ExportTemplate("auto", "a\\auto.p3d", (1.0, 2.0, 3.0), True, 1.0),
    tx.ExportTemplate("big", "a\\big.p3d", (0.0, 0.0, 0.0), True, 1.5),
]


def _reference_matrix(yaw, pitch, roll, k):
    """Scalar single-precision evaluation, element by element."""
    def sc(a):
        r = (f32(a) * f32(3.1415927)) / f32(180.0)
        return f32(math.sin(float(r))), f32(math.cos(float(r)))

    def mul(a, m):
        return [[(a[i][0] * m[0][j] + a[i][1] * m[1][j]) + a[i][2] * m[2][j] for j in range(3)] for i in range(3)]

    z, o, k = f32(0), f32(1), f32(k)
    m = [[k, z, z], [z, k, z], [z, z, k]]
    s, c = sc(yaw)
    m = mul([[c, z, s], [z, o, z], [-s, z, c]], m)
    s, c = sc(pitch)
    m = mul([[o, z, z], [z, c, s], [z, -s, c]], m)
    s, c = sc(roll)
    m = mul([[c, s, z], [-s, c, z], [z, z, o]], m)
    return np.array(m, dtype=np.float32)


def test_matrix_hand_computed():
    # yaw 90, object scale 2, template scale 1.5: M = Ry(90) * 3
    m = tx.object_matrices(records([(0, 0, 90, 0, 0, 2, 0, 1, 0, 2)]), TEMPLATES)[0]
    assert m.dtype == np.float32
    c = f32(math.cos(float(f32(90) * f32(3.1415927) / f32(180))))        # -4.371139e-08
    assert c != 0
    np.testing.assert_array_equal(m, np.array([[f32(3) * c, 0, 3], [0, 3, 0], [-3, 0, f32(3) * c]], np.float32))

    # yaw 90, pitch 30, roll 60, scale 2: M = Rz(60) Rx(30) Ry(90) * 2
    m = tx.object_matrices(records([(0, 0, 90, 30, 60, 2, 0, 1, 0, 0)]), TEMPLATES)[0]
    s30, c30, s60, c60 = 0.5, math.sqrt(3) / 2, math.sqrt(3) / 2, 0.5
    ry = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)
    rx = np.array([[1, 0, 0], [0, c30, s30], [0, -s30, c30]])
    rz = np.array([[c60, s60, 0], [-s60, c60, 0], [0, 0, 1]])
    np.testing.assert_allclose(m, 2 * rz @ rx @ ry, atol=1e-6)
    # single axes, signs spelled out
    m = tx.object_matrices(records([(0, 0, 30, 0, 0, 1, 0, 1, 0, 0), (0, 0, 0, 30, 0, 1, 0, 1, 0, 0),
                                    (0, 0, 0, 0, 30, 1, 0, 1, 0, 0)]), TEMPLATES)
    np.testing.assert_allclose(m[0], [[c30, 0, s30], [0, 1, 0], [-s30, 0, c30]], atol=1e-7)
    np.testing.assert_allclose(m[1], [[1, 0, 0], [0, c30, s30], [0, -s30, c30]], atol=1e-7)
    np.testing.assert_allclose(m[2], [[c30, s30, 0], [-s30, c30, 0], [0, 0, 1]], atol=1e-7)


def test_matrix_bit_exact_against_scalar_reference():
    rng = np.random.default_rng(5)
    n = 300
    rows = [(0, 0, rng.uniform(0, 360), rng.uniform(0, 360), rng.uniform(0, 360), rng.uniform(0.5, 2), 0, i, 0,
             int(rng.integers(0, 3))) for i in range(n)]
    rec = records(rows)
    m = tx.object_matrices(rec, TEMPLATES)
    for i in range(n):
        k = f32(TEMPLATES[rec["template"][i]].scale) * rec["scale"][i]
        ref = _reference_matrix(rec["yaw"][i], rec["pitch"][i], rec["roll"][i], k)
        assert m[i].tobytes() == ref.tobytes()


def test_angles_are_normalised():
    a = tx.normalize_angles(np.array([-10, 370, 360, 0, 725, -725], np.float32))
    assert a.tolist() == [350, 10, 360, 0, 5, 355]
    m = tx.object_matrices(records([(0, 0, -10, 0, 0, 1, 0, 1, 0, 0), (0, 0, 350, 0, 0, 1, 0, 1, 0, 0)]), TEMPLATES)
    assert m[0].tobytes() == m[1].tobytes()


# --------------------------------------------------------------------------
# heights and positions
# --------------------------------------------------------------------------

def test_terrain_height_one_cell():
    # one 10 m cell: NW 1, NE 2, SW 4, SE 8 (row 0 = south)
    h = np.array([[4, 8], [1, 2]], np.float32)
    th = lambda x, z: float(tx.terrain_height(h, 10.0, x, z))
    assert th(0, 10) == 1 and th(10, 10) == 2 and th(0, 0) == 4 and th(10, 0) == 8
    # north-east triangle (NW, NE, SE): from NE, 0.25 west and 0.25 south
    assert th(7.5, 7.5) == (1 - 2) * 0.25 + 2 + (8 - 2) * 0.25 == 3.25
    # south-west triangle (NW, SW, SE): from SW, 0.25 north and 0.25 east
    assert th(2.5, 2.5) == (1 - 4) * 0.25 + 4 + (8 - 4) * 0.25 == 4.25
    # on the diagonal NW-SE both planes agree
    assert th(5, 5) == 4.5
    # not a bilinear blend
    assert th(7.5, 7.5) != 1 * .25 * .75 + 2 * .75 * .75 + 4 * .25 * .25 + 8 * .75 * .25
    # outside the terrain, and in the northernmost row of cells, the result is 0
    assert th(-0.5, 5) == 0 and th(5, -0.5) == 0 and th(20.5, 5) == 0 and th(5, 20.5) == 0
    assert th(5, 10.5) == 0 and th(5, 15) == 0
    # vectorised, float32, and the frame origin shifts the terrain
    r = tx.terrain_height(h, 10.0, np.array([200007.5, 200002.5]), np.array([107.5, 102.5]),
                          frame_left=200000.0, frame_bottom=100.0)
    assert r.dtype == np.float32 and r.tolist() == [3.25, 4.25]


def test_terrain_height_grid():
    # 4 x 4 samples, plane y = 2 * column + 3 * row_from_south: every triangle reproduces the plane
    h = (2 * np.arange(4)[None, :] + 3 * np.arange(4)[:, None]).astype(np.float32)
    x = np.array([0.0, 1.0, 5.0, 7.0, 11.0, 15.0])
    z = np.array([0.0, 7.0, 1.0, 9.0, 4.0, 11.0])
    np.testing.assert_array_equal(tx.terrain_height(h, 4.0, x, z), (2 * x / 4 + 3 * z / 4).astype(np.float32))


def test_positions_bounding_centre_rule():
    # terrain rising to the east: 1 m per 10 m cell
    h = np.tile(np.arange(8, dtype=np.float32), (8, 1))
    rec = records([(1020, 530, 0, 0, 0, 1, 0.5, 1, 0, 0),      # AutoCenter 0
                   (1020, 530, 0, 0, 0, 1, 0.5, 2, 0, 1),      # AutoCenter 1, centre (1, 2, 3)
                   (1020, 530, 90, 0, 0, 2, 0.5, 3, 0, 1)])
    p = tx.object_positions(rec, TEMPLATES, h, (1000.0, 500.0), 10.0)
    assert p.dtype == np.float32 and p.shape == (3, 3)
    # origin placed, height = terrain under the origin + relative height
    assert p[0].tolist() == [20, 2.5, 30]
    # position = origin + centre; height = terrain under the ORIGIN + relative height + centre y
    assert p[1].tolist() == [21, 2.0 + 0.5 + 2, 33]
    # yaw 90, scale 2: centre (1, 2, 3) -> (6, 4, -2)
    np.testing.assert_allclose(p[2], [26, 2.0 + 0.5 + 4, 28], atol=1e-5)
    cx, cy = tx.object_centres(rec, TEMPLATES)
    assert cx[:2].tolist() == [1020, 1021] and cy[:2].tolist() == [530, 533]


# --------------------------------------------------------------------------
# ids, extra dword, names
# --------------------------------------------------------------------------

def test_object_ids():
    rec = records([(0, 0, 0, 0, 0, 1, 0, i, 0, 0) for i in (0, 5, 0xFFFFFF)])
    ids = tx.object_ids(rec, 0)
    assert ids.dtype == np.uint32 and ids.tolist() == [0x01000000, 0x01000005, 0x01FFFFFF]
    assert tx.object_ids(rec, 3).tolist() == [0x04000000, 0x04000005, 0x04FFFFFF]
    assert tx.object_ids(rec, 254)[1] == 0xFF000005
    with pytest.raises(ValueError):
        tx.object_ids(rec, 255)
    with pytest.raises(ValueError):
        tx.object_ids(records([(0, 0, 0, 0, 0, 1, 0, 0x1000000, 0, 0)]), 0)


def test_object_extras():
    rec = records([(0, 0, 0, 0, 0, 1, 0, 1, fl, 0) for fl in range(8)])
    # bit 2 clear: bit 0; bit 2 set: bit 1
    assert tx.object_extras(rec).tolist() == [0, 1, 0, 1, 0, 0, 1, 1]
    assert tx.object_extras(rec, bytes.fromhex("f55f00"))[:2].tolist() == [0x005FF500, 0x005FF501]


def test_object_names():
    assert tx.object_name("dz\\plants\\tree\\t_a.p3d") == "dz\\plants\\tree\\t_a.p3d"
    assert tx.object_name("DZ\\Plants\\T_A.p3d", "") == "DZ\\Plants\\T_A.p3d"
    assert tx.object_name("DZ\\Plants\\T_A.p3d", None) == "DZ\\Plants\\T_A.p3d"
    # archive branch
    assert tx.object_name("t_a.p3d", "p:/addons\\Plants2.pbo") == "ca\\Plants2\\t_a.p3d"
    assert tx.object_name("sub\\t_a.p3d", "plants") == "ca\\plants\\sub\\t_a.p3d"
    # cut at the last "\ca\"
    assert tx.object_name("P:\\x\\CA\\y\\ca\\rocks\\r.p3d") == "ca\\rocks\\r.p3d"
    assert tx.object_name("p:\\Ca\\Rocks\\r.p3d") == "Ca\\Rocks\\r.p3d"
    assert tx.object_name("ca\\rocks\\r.p3d") == "ca\\rocks\\r.p3d"
    # below the root folder: lower-cased remainder
    assert tx.object_name("P:\\DZ\\Rocks\\R.p3d", root="p:\\") == "dz\\rocks\\r.p3d"
    assert tx.object_name("P:\\DZ\\Rocks\\R.p3d", root="P:") == "dz\\rocks\\r.p3d"
    assert tx.object_name("Q:\\DZ\\Rocks\\R.p3d", root="p:\\") == "Q:\\DZ\\Rocks\\R.p3d"
    assert tx.object_names(TEMPLATES) == ["a\\plain.p3d", "a\\auto.p3d", "a\\big.p3d"]
    assert tx.object_names({7: TEMPLATES[0]}) == {7: "a\\plain.p3d"}


# --------------------------------------------------------------------------
# export
# --------------------------------------------------------------------------

def test_export_wrp_synthetic(tmp_path):
    h = np.tile(np.arange(8, dtype=np.float32), (8, 1))
    mat = np.ones((4, 4), np.uint16)
    lay_a = records([(1020, 530, 0, 0, 0, 1, 0.5, 7, 0, 1), (1030, 530, 0, 0, 0, 1, 0, 8, 1, 0)])
    lay_b = records([(1040, 540, 90, 0, 0, 2, 0, 0, 0, 2)])
    lay_hidden = records([(1040, 540, 0, 0, 0, 1, 0, 3, 0, 0)])
    lay_unknown = records([(1040, 540, 0, 0, 0, 1, 0, 4, 0, 9), (1050, 540, 0, 0, 0, 1, 0, 5, 0, 0)])
    p = tmp_path / "w.wrp"
    r = tx.export_wrp(p, heights=h, cell_size=10.0, frame_left=1000.0, frame_bottom=500.0, material_index=mat,
                      materials=["x\\data\\layers\\p_000-000_l00.rvmat"], texture_cell_size=20.0,
                      layers=[(30, False, lay_b), (10, False, lay_a), (20, True, lay_hidden), (40, False, lay_unknown)],
                      templates=TEMPLATES)
    assert r == {"objects": 4, "skipped": 1, "size": p.stat().st_size}
    assert (tmp_path / "w.hpp").read_bytes() == b""
    w = read_world(p)
    assert w.meta["format"] == "1WZD" and w.cell_size == 10.0
    assert w.materials == ["", "x\\data\\layers\\p_000-000_l00.rvmat"]
    # layers sorted by id and numbered 1.. in that order; the hidden one keeps its number
    assert [hex(i) for i in w.objects["id"].tolist()] ==["0x1000007", "0x1000008", "0x3000000", "0x4000005"]
    assert [w.models[i] for i in w.objects["model"]] == ["a\\auto.p3d", "a\\plain.p3d", "a\\big.p3d", "a\\plain.p3d"]
    assert w.meta["object_extra"].tolist() == [0, 1, 0, 0]
    assert w.positions[0].tolist() == [21, 4.5, 33]
    # the file holds the columns of M: rows aside / up / dir
    m = tx.object_matrices(lay_b, TEMPLATES)[0]
    np.testing.assert_array_equal(w.objects["transform"][2, :3], m.T)
    np.testing.assert_allclose(w.objects["transform"][2, :3], [[0, 0, -3], [0, 3, 0], [3, 0, 0]], atol=1e-6)
    # a mapping of templates gives the same file
    q = tmp_path / "w2.wrp"
    tx.export_wrp(q, heights=h, cell_size=10.0, frame_left=1000.0, frame_bottom=500.0, material_index=mat,
                  materials=["", "x\\data\\layers\\p_000-000_l00.rvmat"], texture_cell_size=20.0,
                  layers=[(10, False, lay_a), (20, True, lay_hidden), (30, False, lay_b), (40, False, lay_unknown)],
                  templates=dict(enumerate(TEMPLATES)), hpp=False)
    assert q.read_bytes() == p.read_bytes() and not (tmp_path / "w2.hpp").exists()


import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pytest

from terrainbuilder import png, layers as tl


# --------------------------------------------------------------------------
# sampler
# --------------------------------------------------------------------------

def _settings(**kw):
    base = dict(grid_size=1024, cell_size=10.0, sat_grid_cell_size=48,
                output_root=r"p:\ngs\isoladicapraia")
    base.update(kw)
    grid_size, cell_size, sat = base.pop("grid_size"), base.pop("cell_size"), base.pop("sat_grid_cell_size")
    return tl.LayerSettings.from_values(grid_size, cell_size, sat, **base)


def test_settings_paths():
    s = _settings()
    assert s.layers_prefix == r"ngs\isoladicapraia\data\layers"
    assert Path(s.out_dir) == Path(r"p:\ngs\isoladicapraia\data\layers")
    assert str(s.root).lower() == "p:\\"
    assert s.mask_suffix == "lca" and _settings(max_materials=4).mask_suffix == "lco"


def test_sampler_sample_numbers():
    g = tl.sampler(_settings(), 10240)
    assert (g.n, g.step, g.tile, g.offset) == (22, 480, 512, 16)
    assert g.origin(0, 0) == (-16, -16) and g.origin(10, 11) == (4784, 5264)
    # the texture layer size does not change the layout as long as it divides the tile grid
    assert tl.sampler(_settings(texture_layer_cells=4), 10240) == g


def test_sampler_power_of_two_has_no_overlap():
    g = tl.sampler(_settings(grid_size=64, sat_grid_cell_size=16), 1024)
    assert (g.n, g.step, g.tile, g.offset) == (4, 256, 256, 0)


def test_sampler_errors():
    with pytest.raises(tl.TexelMappingError, match="texel mapping"):
        tl.sampler(_settings(), 10000)
    with pytest.raises(ValueError, match="multiple of texture grid"):
        tl.sampler(_settings(texture_layer_cells=5), 10240)
    assert issubclass(tl.TexelMappingError, ValueError)


def test_dialog_sampler_sample_numbers():
    d = tl.dialog_sampler(512, 16, 1.0, 10.0, 4, 10240.0)
    assert d.tile_size == 496 and d.tile_coverage == 496.0 and d.wanted_sat_grid == 49.6
    assert d.sat_grid_cell_size == 48
    assert d.effective_coverage == 480.0 and d.effective_tile_size == 480
    assert d.overlap == 32 and d.tiles_per_row == 22
    assert d.overlap_area == pytest.approx((512 * 512 - 480 * 480) * 100 / (512 * 512))
    # a value exactly on a multiple is kept
    assert tl.dialog_sampler(512, 32, 1.0, 10.0, 4, 10240.0).sat_grid_cell_size == 48
    assert tl.dialog_sampler(512, 33, 1.0, 10.0, 4, 10240.0).sat_grid_cell_size == 32


# --------------------------------------------------------------------------
# images
# --------------------------------------------------------------------------

def _bmp_bytes(img):
    """24-bit bottom-up BMP of an (H, W, 3) RGB array."""
    h, w = img.shape[:2]
    stride = (w * 3 + 3) & ~3
    rows = np.zeros((h, stride), np.uint8)
    rows[:, :w * 3] = img[::-1, :, ::-1].reshape(h, w * 3)
    head = b"BM" + struct.pack("<IHHI", 54 + rows.size, 0, 0, 54)
    head += struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, rows.size, 2835, 2835, 0, 0)
    return head + rows.tobytes()


def test_read_bmp(tmp_path):
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (5, 7, 3), dtype=np.uint8)      # 7 * 3 = 21 bytes: padded rows
    p = tmp_path / "a.bmp"
    p.write_bytes(_bmp_bytes(img))
    got = tl.read_bmp(p)
    assert got.shape == (5, 7, 3)
    assert np.array_equal(np.asarray(got), img)
    assert np.array_equal(tl.read_image(p), img)
    del got
    p2 = tmp_path / "bad.bmp"
    p2.write_bytes(b"XX" + bytes(60))
    with pytest.raises(ValueError):
        tl.read_bmp(p2)


def test_satellite_tile_copy_and_edge_clamp():
    rng = np.random.default_rng(2)
    img = rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)
    s = _settings(grid_size=8, cell_size=1.0, sat_grid_cell_size=2)
    g = tl.sampler(s, 96)
    assert (g.n, g.step, g.tile, g.offset) == (4, 24, 32, 4)
    # interior tile: a plain copy
    t = tl.satellite_tile(img, g, 1, 2)
    assert t.shape == (32, 32, 3)
    assert np.array_equal(t, img[44:76, 20:52])
    # north-west corner: the outermost row / column is repeated, the corner texel fills the corner
    t = tl.satellite_tile(img, g, 0, 0)
    assert np.array_equal(t[4:, 4:], img[:28, :28])
    assert (t[:4, :4] == img[0, 0]).all()
    assert np.array_equal(t[:4, 4:], np.repeat(img[:1, :28], 4, axis=0))
    assert np.array_equal(t[4:, :4], np.repeat(img[:28, :1], 4, axis=1))
    # south-east corner
    t = tl.satellite_tile(img, g, 3, 3)
    assert np.array_equal(t[:28, :28], img[68:, 68:])
    assert (t[28:, 28:] == img[95, 95]).all()
    assert np.array_equal(t[28:, :28], np.repeat(img[95:, 68:], 4, axis=0))
    assert tl.satellite_name(3, 12) == "S_003_012_lco.png"
    assert tl.mask_name(3, 12) == "M_003_012_lca.png" and tl.mask_name(3, 12, 4) == "M_003_012_lco.png"
    assert tl.normal_name(3, 12) == "N_003_012_nohq.png" and tl.normal_name(3, 12, "no") == "N_003_012_no.png"


# --------------------------------------------------------------------------
# PNG
# --------------------------------------------------------------------------

def _chunks(data):
    pos, out = 8, []
    while pos < len(data):
        n, tag = struct.unpack_from(">I4s", data, pos)
        body = data[pos + 8:pos + 8 + n]
        assert struct.unpack_from(">I", data, pos + 8 + n)[0] == zlib.crc32(tag + body)
        out.append((tag, body))
        pos += 12 + n
    return out


@pytest.mark.parametrize("channels", [3, 4])
def test_png_round_trip_and_layout(channels):
    rng = np.random.default_rng(channels)
    img = rng.integers(0, 256, (70, 90, channels), dtype=np.uint8)
    yy, xx = np.mgrid[0:70, 0:90]
    img[:35, :, 0] = (xx[:35] * 2 + yy[:35]) & 255          # smooth part: other filters win
    img[:35, :, 1] = yy[:35]
    data = png.encode_png(img)
    assert np.array_equal(png.decode_png(data), img)
    chunks = _chunks(data)
    tags = [t for t, _ in chunks]
    assert tags[:2] == [b"IHDR", b"sBIT"] and tags[-1] == b"IEND"
    assert set(tags[2:-1]) == {b"IDAT"}
    assert chunks[0][1] == struct.pack(">IIBBBBB", 90, 70, 8, 2 if channels == 3 else 6, 0, 0, 0)
    assert chunks[1][1] == b"\x08" * channels
    idat = [b for t, b in chunks if t == b"IDAT"]
    assert len(idat) > 1 and all(len(b) == 8192 for b in idat[:-1]) and 0 < len(idat[-1]) <= 8192
    raw = zlib.decompress(b"".join(idat))
    assert raw == png.filter_rows(img)
    filters = set(raw[::90 * channels + 1])
    assert len(filters) > 1 and filters <= {0, 1, 2, 3, 4}


def test_png_filter_choice():
    # a constant row costs nothing with filter 0 only when it is zero; ties go to the lowest filter
    img = np.zeros((3, 4, 3), np.uint8)
    img[1] = 200
    img[2] = 200
    raw = png.filter_rows(img)
    assert [raw[i * 13] for i in range(3)] == [0, 1, 2]
    # row 1: "sub" leaves 3 bytes of 200 (cost 3 * 56), "none" would cost 12 * 56
    assert raw[14:26] == bytes([200, 200, 200] + [0] * 9)


def test_png_reader_palette_grey_and_filters():
    def make(w, h, depth, ctype, rows, extra=b""):
        def ch(t, d):
            return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
        return (png.SIGNATURE + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, ctype, 0, 0, 0)) + extra
                + ch(b"IDAT", zlib.compress(rows)) + ch(b"IEND", b""))

    def ch(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))

    pal = bytes([10, 20, 30, 40, 50, 60, 70, 80, 90])
    data = make(3, 2, 8, 3, bytes([0, 0, 1, 2, 0, 2, 2, 0]), ch(b"PLTE", pal))
    got = png.decode_png(data)
    assert got.tolist() == [[[10, 20, 30], [40, 50, 60], [70, 80, 90]], [[70, 80, 90], [70, 80, 90], [10, 20, 30]]]
    assert png.decode_png(data, expand_palette=False)[:, :, 0].tolist() == [[0, 1, 2], [2, 2, 0]]
    # 2-bit palette with transparency: indices 0,1,2 packed as 00 01 10 (00)
    data = make(3, 1, 2, 3, bytes([0, 0b00011000]), ch(b"PLTE", pal) + ch(b"tRNS", bytes([0, 128])))
    assert png.decode_png(data).tolist() == [[[10, 20, 30, 0], [40, 50, 60, 128], [70, 80, 90, 255]]]
    # 1-bit grey
    data = make(5, 1, 1, 0, bytes([0, 0b10110000]))
    assert png.decode_png(data)[0, :, 0].tolist() == [255, 0, 255, 255, 0]
    # grey + alpha with every filter type, built by hand: the decoder must undo them
    img = np.arange(40, dtype=np.uint8).reshape(5, 4, 2) * 7
    flat = img.reshape(5, 8).astype(int)
    rows = bytearray()
    for y, ft in enumerate([0, 1, 2, 3, 4]):
        rows.append(ft)
        for i in range(8):
            a = flat[y, i - 2] if i >= 2 else 0
            b = flat[y - 1, i] if y else 0
            c = flat[y - 1, i - 2] if y and i >= 2 else 0
            p = a + b - c
            paeth = a if abs(p - a) <= abs(p - b) and abs(p - a) <= abs(p - c) else (b if abs(p - b) <= abs(p - c) else c)
            pred = [0, a, b, (a + b) >> 1, paeth][ft]
            rows.append((flat[y, i] - pred) & 255)
    assert np.array_equal(png.decode_png(make(4, 5, 8, 4, bytes(rows))), img)
    with pytest.raises(png.PngError):
        png.decode_png(b"not a png at all")
    with pytest.raises(png.PngError):
        png.decode_png(make(1, 1, 16, 2, bytes(7)))


# --------------------------------------------------------------------------
# colour table, mask tile
# --------------------------------------------------------------------------

PURE6 = [((255, 255, 0), 0), ((0, 255, 0), 1), ((139, 69, 19), 2), ((129, 85, 63), 2),
         ((128, 128, 128), 3), ((255, 0, 0), 4), ((0, 0, 255), 5)]


def _index(c):
    return (c[0] >> 3) << 10 | (c[1] >> 3) << 5 | (c[2] >> 3)


def test_legend_palette_collapses_runs():
    row = np.array([[[1, 2, 3]] * 3 + [[9, 9, 9]] + [[1, 2, 3]] * 2, [[7, 7, 7]] * 6], np.uint8)
    assert tl.legend_palette(row).tolist() == [[1, 2, 3], [9, 9, 9], [1, 2, 3]]


def test_colour_table_pure_and_nearest():
    pal = np.array([c for c, _ in PURE6], np.uint8)
    a, b, t = tl.build_colour_table(pal, PURE6)
    assert a.shape == b.shape == t.shape == (32768,) and not t.any()
    for c, layer in PURE6:
        assert a[_index(c)] == layer and b[_index(c)] == layer
    # any other colour takes the nearest legend colour
    assert a[_index((250, 10, 10))] == 4 and a[_index((10, 10, 200))] == 5 and a[_index((120, 130, 125))] == 3
    with pytest.raises(ValueError, match="No pure colors"):
        tl.build_colour_table(pal, [])


def test_colour_table_blend_between_anchors():
    # legend row: red, three in-between colours, blue; only red and blue are pure
    pal = np.array([(248, 0, 0), (192, 0, 64), (128, 0, 128), (64, 0, 192), (0, 0, 248)], np.uint8)
    a, b, t = tl.build_colour_table(pal, [((248, 0, 0), 0), ((0, 0, 248), 1)])
    i = _index((128, 0, 128))
    assert (a[i], b[i], t[i]) == (0, 1, np.float32(0.5))
    i = _index((192, 0, 64))
    assert (a[i], b[i], t[i]) == (0, 1, np.float32(0.25))
    i = _index((248, 0, 0))
    assert (a[i], b[i], t[i]) == (0, 0, 0)


def _stripe_mask(layers, size=128, counts=None):
    """A (size, size, 3) mask image with one vertical stripe per given layer."""
    colour = {l: c for c, l in reversed(PURE6)}
    img = np.zeros((size, size, 3), np.uint8)
    edges = np.linspace(0, size, len(layers) + 1).astype(int) if counts is None else np.cumsum([0] + counts)
    for k, l in enumerate(layers):
        img[:, edges[k]:edges[k + 1]] = colour[l]
    return img


SLOT_PIXELS = [(0, 0, 0, 255), (255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255), (0, 0, 255, 128), (0, 0, 255, 0)]


def _one_tile(**kw):
    s = _settings(grid_size=8, cell_size=1.0, sat_grid_cell_size=8, **kw)
    return s, tl.sampler(s, 128)


def test_mask_tile_slot_encoding():
    table = tl.build_colour_table(np.array([c for c, _ in PURE6], np.uint8), PURE6)
    s, g = _one_tile()
    assert (g.n, g.step, g.tile, g.offset) == (1, 128, 128, 0)
    # layers 5, 3, 0, 4: slots go by ascending layer index whatever the order in the image
    img = _stripe_mask([5, 3, 0, 4])
    mt = tl.mask_tile(img, g, 0, 0, table, 6)
    assert mt.slots == [0, 3, 4, 5]
    assert mt.pixels.shape == (128, 128, 4) and mt.weights.shape == (128, 128, 4)
    for stripe, layer in enumerate([5, 3, 0, 4]):
        slot = mt.slots.index(layer)
        assert tuple(mt.pixels[5, stripe * 32 + 3]) == SLOT_PIXELS[slot]
        w = [0] * 4
        w[slot] = 255
        assert mt.weights[5, stripe * 32 + 3].tolist() == w
    # one surface: everything is slot 0
    mt = tl.mask_tile(_stripe_mask([2]), g, 0, 0, table, 6)
    assert mt.slots == [2] and (mt.pixels == (0, 0, 0, 255)).all()


def test_mask_tile_five_layers_alpha_spread():
    table = tl.build_colour_table(np.array([c for c, _ in PURE6], np.uint8), PURE6)
    s, g = _one_tile()
    # stripes of 24 px for slots 0..3, the rest (32 px) slot 4
    img = _stripe_mask([0, 1, 2, 3, 4], counts=[24, 24, 24, 24, 32])
    mt = tl.mask_tile(img, g, 0, 0, table, 6)
    assert mt.slots == [0, 1, 2, 3, 4]
    row = mt.pixels[64]
    assert tuple(row[100]) == (0, 0, 255, 128) and tuple(row[80]) == (0, 0, 255, 255)
    assert tuple(row[10]) == (0, 0, 0, 255) and tuple(row[30]) == (255, 0, 0, 255)
    # nothing to spread here: the pixels next to blue already have alpha 255
    assert (row[48:72] == (0, 255, 0, 255)).all()
    # slot 4 next to slot 0: its alpha 128 moves 8 pixels into the area without blue
    img = _stripe_mask([4, 0, 1, 2, 3], counts=[32, 24, 24, 24, 24])
    mt = tl.mask_tile(img, g, 0, 0, table, 6)
    row = mt.pixels[64]
    assert (row[:32] == (0, 0, 255, 128)).all()
    assert (row[32:40] == (0, 0, 0, 128)).all() and (row[40:56] == (0, 0, 0, 255)).all()


def test_mask_tile_six_layers_runs():
    # six surfaces in one tile: the slot arrangement is not checked against Terrain Builder's output, only its shape is checked
    table = tl.build_colour_table(np.array([c for c, _ in PURE6], np.uint8), PURE6)
    s, g = _one_tile()
    img = _stripe_mask([0, 1, 2, 3, 4, 5])
    mt = tl.mask_tile(img, g, 0, 0, table, 6)
    assert sorted(mt.slots) == [0, 1, 2, 3, 4, 5]
    seen = {tuple(p) for p in mt.pixels[:, ::4].reshape(-1, 4)[:, :3].tolist()}
    assert seen == {(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255)}
    # surfaces that never touch get slots 3 and 5 (stripes 0 and 5 are the farthest apart)
    assert {mt.slots[3], mt.slots[5]} <= {0, 1, 2, 3, 4, 5}


def test_mask_tile_four_material_mode_drops_and_rgb():
    table = tl.build_colour_table(np.array([c for c, _ in PURE6], np.uint8), PURE6)
    s, g = _one_tile(max_materials=4)
    # five surfaces, the narrowest one (layer 4) is dropped
    img = _stripe_mask([0, 1, 2, 3, 4], counts=[30, 30, 30, 30, 8])
    mt = tl.mask_tile(img, g, 0, 0, table, 6, 4)
    assert mt.slots == [0, 1, 2, 3] and mt.pixels.shape == (128, 128, 3)
    assert tuple(mt.pixels[0, 100]) == (0, 0, 255)
    # a pixel whose surface was dropped gets equal weights
    assert mt.weights[0, 125].tolist() == [64, 64, 64, 64]
    with pytest.raises(ValueError, match="Bad materials count"):
        tl.mask_tile(img, g, 0, 0, table, 6, 3)


def test_usage_ignores_margin():
    table = tl.build_colour_table(np.array([c for c, _ in PURE6], np.uint8), PURE6)
    s = _settings(grid_size=8, cell_size=1.0, sat_grid_cell_size=2)
    g = tl.sampler(s, 96)                      # step 24, tile 32, offset 4
    img = np.zeros((96, 96, 3), np.uint8)
    img[:] = (255, 255, 0)                     # layer 0 everywhere ...
    img[:, 48:] = (0, 255, 0)                  # ... layer 1 east of x = 48
    # tile 1: columns 20..51, the last 4 (the margin) are layer 1 -> still two surfaces
    mt = tl.mask_tile(img, g, 1, 0, table, 6)
    assert mt.slots == [0, 1]
    spans = tl.material_cells(s, g)
    masks = tl.cell_slot_masks(mt.weights, spans)
    # local cells west to east: the first sees only slot 0, the last includes the margin
    assert masks.tolist() == [[1, 3], [1, 3]]


def test_material_cells_sample_geometry():
    s = _settings()
    g = tl.sampler(s, 10240)
    x0, x1, y0, y1 = tl.material_cells(s, g)
    assert len(x0) == 48
    assert (x0[0], x1[0]) == (0, 26) and (x0[1], x1[1]) == (26, 36) and (x0[47], x1[47]) == (486, 512)
    # rows are counted from the south: local row 0 is at the bottom of the image
    assert (y0[0], y1[0]) == (486, 512) and (y0[47], y1[47]) == (0, 26) and (y0[1], y1[1]) == (476, 486)


# --------------------------------------------------------------------------
# rvmat
# --------------------------------------------------------------------------

def _layer_set():
    layers = [tl.SurfaceLayer("sand", r"a\sand_mco.paa", r"a\sand.rvmat", r"A\Sand_nohq.png", r"A\Sand_ca.png"),
              tl.SurfaceLayer("grass", r"a\grass_mco.paa", r"a\grass.rvmat", r"a\grass_nohq.paa", r"a\grass_ca.paa"),
              tl.SurfaceLayer("rock", r"a\rock_mco.paa", r"a\rock.rvmat", r"a\rock_nohq.paa", r"a\rock_ca.paa")]
    ten = (10, 0, 0, 0, 10, 0, 0, 0, 10, 0, 0, 0)
    return tl.LayerSet(layers, ambient=(0.9, 0.9, 0.9, 1), diffuse=(0.9, 0.9, 0.9, 1),
                       forced_diffuse=(0.02, 0.02, 0.02, 1), emmisive=(0, 0, 0, 0), texgen1=ten, texgen2=ten)


def _block(name, *lines):
    return [f"class {name}", "{"] + ["\t" + l for l in lines] + ["};"]


def _texgen(name, source, aside, up, dir_, pos):
    return _block(name, f'uvSource="{source}";', "class uvTransform", "{", f"\taside[]={{{aside}}};",
                  f"\tup[]={{{up}}};", f"\tdir[]={{{dir_}}};", f"\tpos[]={{{pos}}};", "};")


def _expected_head(mask="m_010_010_lca.png"):
    world = ("0.001953125,0,0", "0,0,0.001953125", "0,-0.001953125,0", "-9.34375,10.65625,0")
    ten = ("10,0,0", "0,10,0", "0,0,10", "0,0,0")
    lines = ["ambient[]={0.89999998,0.89999998,0.89999998,1};",
             "diffuse[]={0.89999998,0.89999998,0.89999998,1};",
             "forcedDiffuse[]={0.02,0.02,0.02,1};",
             "emmisive[]={0,0,0,0};",
             "specular[]={0,0,0,0};",
             "specularPower=0;"]
    lines += _block("Stage0", r'texture="ngs\isoladicapraia\data\layers\s_010_010_lco.png";', "texGen=3;")
    lines += _block("Stage1", rf'texture="ngs\isoladicapraia\data\layers\{mask}";', "texGen=4;")
    lines += _texgen("TexGen3", "worldPos", *world) + _texgen("TexGen4", "worldPos", *world)
    lines += _texgen("TexGen0", "tex", "1,0,0", "0,1,0", "0,0,1", "0,0,0")
    lines += _texgen("TexGen1", "tex", *ten) + _texgen("TexGen2", "tex", *ten)
    return lines


def _join(lines):
    return ("\r\n".join(lines) + "\r\n").encode("ascii")


def test_rvmat_name():
    assert tl.rvmat_name(10, 11, [1, -1, 4, 5]) == "P_010-011_L01_N_L04_L05.rvmat"
    assert tl.rvmat_name(0, 0, [0]) == "P_000-000_L00.rvmat"


def test_rvmat_text_six_material_mode():
    s = _settings(output_root=r"P:\NGS\IsolaDiCapraia")          # texture paths are lower-cased
    g = tl.sampler(s, 10240)
    lines = _expected_head()
    lines += ['PixelShaderID="TerrainX";', 'VertexShaderID="Terrain";']
    lines += _block("Stage2", 'texture="#(rgb,1,1,1)color(0.5,0.5,0.5,1,cdt)";', "texGen=0;")
    lines += _block("Stage3", r'texture="A\Sand_nohq.png";', "texGen=1;")
    lines += _block("Stage4", r'texture="A\Sand_ca.png";', "texGen=2;")
    lines += _block("Stage5", 'texture="";', "texGen=1;")
    lines += _block("Stage6", 'texture="";', "texGen=2;")
    lines += _block("Stage7", r'texture="a\rock_nohq.paa";', "texGen=1;")
    lines += _block("Stage8", r'texture="a\rock_ca.paa";', "texGen=2;")
    assert tl.rvmat_text(s, g, 10, 10, [0, -1, 2], _layer_set()) == _join(lines)


def test_rvmat_text_five_and_four_material_modes():
    # texts of these two modes are not checked against Terrain Builder's output; this pins the documented layout
    s = _settings(max_materials=5, normal_suffix="")
    g = tl.sampler(s, 10240)
    text = tl.rvmat_text(s, g, 10, 10, [1], _layer_set()).decode("ascii")
    assert 'PixelShaderID="TerrainSNX";\r\n' in text
    assert text.endswith("\r\n".join(_block(
        "Stage14", r'texture="ngs\isoladicapraia\data\layers\n_010_010_nohq.png";', "texGen=3;")) + "\r\n")
    s = _settings(max_materials=4)
    lines = _expected_head("m_010_010_lco.png")
    lines += ['PixelShaderID="Terrain5";', 'VertexShaderID="Terrain";']
    lines += _block("Stage2", r'texture="a\sand_mco.paa";', "texGen=0;")
    lines += _block("Stage3", r'texture="A\Sand_nohq.png";', "texGen=1;")
    lines += _block("Stage4", r'texture="A\Sand_ca.png";', "texGen=2;")
    lines += _block("Stage5", r'texture="a\rock_mco.paa";', "texGen=0;")
    lines += _block("Stage6", r'texture="a\rock_nohq.paa";', "texGen=1;")
    lines += _block("Stage7", r'texture="a\rock_ca.paa";', "texGen=2;")
    assert tl.rvmat_text(s, g, 10, 10, [0, -1, 2], _layer_set()) == _join(lines)


# --------------------------------------------------------------------------
# a whole (tiny) project
# --------------------------------------------------------------------------

RVMAT = """ambient[] = {0.9,0.9,0.9,1};
diffuse[] = {0.9,0.9,0.9,1};
forcedDiffuse[] = {0.02,0.02,0.02,1};
emmisive[] = {0,0,0,0};
class Stage1 { texture="t\\%s_nohq.paa"; uvSource="tex";
  class uvTransform { aside[] = {10,0,0}; up[] = {0,10,0}; dir[] = {0,0,10}; pos[] = {0,0,0}; }; };
class Stage2 { texture="t\\%s_ca.paa"; uvSource="tex";
  class uvTransform { aside[] = {10,0,0}; up[] = {0,10,0}; dir[] = {0,0,10}; pos[] = {0,0,0}; }; };
"""

LAYERS_CFG = """class Layers
{
	class sand { texture = "t\\sand_mco.paa"; material = "t\\sand.rvmat"; };
	class grass { texture = "t\\grass_mco.paa"; material = "t\\grass.rvmat"; };
	class rock { texture = "t\\rock_mco.paa"; material = "t\\rock.rvmat"; };
};
class Legend
{
	picture = "t\\legend.png";
	class Colors
	{
		sand[] = {{255,255,0}};
		GRASS[] = {{0,255,0}};
		rock[] = {{128,128,128},{255,0,0}};
		water[] = {{0,0,255}};
	};
};
"""


@pytest.fixture
def tiny(tmp_path):
    root = tmp_path / "root"
    (root / "t").mkdir(parents=True)
    for n in ("sand", "grass", "rock"):
        (root / "t" / f"{n}.rvmat").write_text(RVMAT % (n, n))
    (root / "t" / "layers.cfg").write_text(LAYERS_CFG)
    legend = np.zeros((2, 8, 3), np.uint8)
    legend[:, 0:2] = (255, 255, 0)
    legend[:, 2:4] = (0, 255, 0)
    legend[:, 4:6] = (128, 128, 128)
    legend[:, 6:8] = (255, 0, 0)
    png.write_png(root / "t" / "legend.png", legend)
    # 8 x 8 cells of 1 m, tiles of 4 cells, 32 px image: step 16, tile 16, no overlap, 2 x 2 tiles
    settings = tl.LayerSettings.from_values(8, 1.0, 4, layers_prefix=r"t\data\layers", root=root,
                                            out_dir=tmp_path / "out")
    mask = np.zeros((32, 32, 3), np.uint8)
    mask[:] = (255, 255, 0)            # sand
    mask[:16, 16:] = (0, 255, 0)       # north-east tile: grass ...
    mask[8:16, 24:] = (255, 0, 0)      # ... with rock in its south-east quarter
    rng = np.random.default_rng(5)
    sat = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
    return settings, sat, mask, root / "t" / "layers.cfg"


def test_read_layer_set(tiny):
    settings, sat, mask, cfg = tiny
    ls = tl.read_layer_set(cfg, root=settings.root)
    assert [l.name for l in ls.layers] == ["sand", "grass", "rock"]
    assert ls.layers[1].stage1 == r"t\grass_nohq.paa" and ls.layers[1].stage2 == r"t\grass_ca.paa"
    assert ls.pure_colors == [((255, 255, 0), 0), ((0, 255, 0), 1), ((128, 128, 128), 2), ((255, 0, 0), 2)]
    assert ls.unknown_surfaces == ["water"]
    assert ls.texgen0 == (1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0) and ls.texgen1[0] == 10
    assert ls.ambient == (0.9, 0.9, 0.9, 1.0) and ls.forced_diffuse == (0.02, 0.02, 0.02, 1.0)


def test_generate_layers_tiny(tiny):
    settings, sat, mask, cfg = tiny
    seen = []
    res = tl.generate_layers(settings, sat, mask, cfg, progress=lambda d, t: seen.append((d, t)))
    out = Path(settings.out_dir)
    assert seen == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert res.grid == tl.TileGrid(2, 16, 16, 0, 32)
    names = sorted(p.name for p in out.iterdir())
    assert names == sorted(
        [f"S_{x:03d}_{y:03d}_lco.png" for x in range(2) for y in range(2)]
        + [f"M_{x:03d}_{y:03d}_lca.png" for x in range(2) for y in range(2)]
        + ["P_000-000_L00.rvmat", "P_000-001_L00.rvmat", "P_001-001_L00.rvmat",
           "P_001-000_L01_N.rvmat", "P_001-000_N_L02.rvmat"])
    assert sorted(p.name for p in res.files) == names
    assert res.materials == [""] + [r"t\data\layers" + "\\" + n for n in (
        "P_000-000_L00.rvmat", "P_000-001_L00.rvmat", "P_001-000_L01_N.rvmat", "P_001-000_N_L02.rvmat",
        "P_001-001_L00.rvmat")]
    assert res.tile_slots == {(0, 0): [0], (1, 0): [1, 2], (0, 1): [0], (1, 1): [0]}
    idx = res.material_index
    assert idx.dtype == np.uint16 and idx.shape == (8, 8)
    # row 0 = south: the southern half belongs to tile row y = 1
    assert (idx[:4, :4] == 2).all() and (idx[:4, 4:] == 5).all()
    assert (idx[4:, :4] == 1).all()
    assert (idx[4:6, 4:6] == 3).all() and (idx[6:, 4:] == 3).all()     # grass
    assert (idx[4:6, 6:] == 4).all()                                     # rock, south-east quarter of the tile
    assert np.array_equal(png.read_png(out / "S_001_000_lco.png"), sat[:16, 16:])
    m = png.read_png(out / "M_001_000_lca.png")
    assert tuple(m[0, 0]) == (0, 0, 0, 255) and tuple(m[12, 12]) == (255, 0, 0, 255)
    text = (out / "P_001-000_N_L02.rvmat").read_bytes()
    assert b'texture="t\\data\\layers\\m_001_000_lca.png";\r\n' in text
    assert b'class Stage3\r\n{\r\n\ttexture="";' in text and b'texture="t\\rock_nohq.paa";' in text
    # the same with one thread, a subset and no images
    for p in out.iterdir():
        p.unlink()
    sub = tl.generate_layers(settings, sat, mask, cfg, tiles=[(1, 0)], write_png=False, workers=1)
    assert sorted(p.name for p in out.iterdir()) == ["P_001-000_L01_N.rvmat", "P_001-000_N_L02.rvmat"]
    assert sub.materials == ["", r"t\data\layers\P_001-000_L01_N.rvmat", r"t\data\layers\P_001-000_N_L02.rvmat"]
    assert np.array_equal(sub.material_index != 0, (idx == 3) | (idx == 4))
    assert np.array_equal(sub.material_index[4:, 4:], idx[4:, 4:] - 2)


def test_generate_layers_fallback_clean_and_errors(tiny):
    settings, sat, mask, cfg = tiny
    out = Path(settings.out_dir)
    out.mkdir()
    (out / "P_001-000_OLD.rvmat").write_text("x")
    (out / "P_000-000_OLD.rvmat").write_text("x")
    res = tl.generate_layers(settings, None, mask, cfg, tiles=[(1, 0)], fallback_tiles=[(1, 0)], clean=True)
    # only the regenerated tile is cleaned; the fallback writes one material of the first surface
    assert sorted(p.name for p in out.iterdir()) == ["P_000-000_OLD.rvmat", "P_001-000_L00.rvmat"]
    assert res.materials == ["", r"t\data\layers\P_001-000_L00.rvmat"]
    assert (res.material_index[4:, 4:] == 1).all() and not res.material_index[:4].any()
    settings.imagery_width = 64
    with pytest.raises(NotImplementedError, match="resampl"):
        tl.generate_layers(settings, sat, None, cfg)
    settings.imagery_width = None
    with pytest.raises(tl.TexelMappingError):
        tl.generate_layers(settings, sat[:31, :31], None, cfg)
    with pytest.raises(ValueError, match="outside"):
        tl.generate_layers(settings, sat, None, cfg, tiles=[(2, 0)])


def test_overhanging_tiles_skip_cells_outside_the_map(tiny):
    settings, sat, mask, cfg = tiny
    # 6 x 6 cells with tiles of 4: the last tile row / column hangs over the edge by 2 cells
    s = tl.LayerSettings.from_values(6, 1.0, 4, layers_prefix="x", root=settings.root, out_dir=settings.out_dir)
    img = np.zeros((24, 24, 3), np.uint8)
    img[:] = (255, 255, 0)
    res = tl.generate_layers(s, None, img, cfg, write_png=False)
    assert res.grid == tl.TileGrid(2, 16, 16, 0, 24)
    assert res.material_index.shape == (6, 6)
    # sorted names: 000-000, 000-001, 001-000, 001-001
    assert res.materials[1:] == [rf"x\P_{x:03d}-{y:03d}_L00.rvmat" for x in range(2) for y in range(2)]
    assert (res.material_index[2:, :4] == 1).all() and (res.material_index[:2, :4] == 2).all()
    assert (res.material_index[2:, 4:] == 3).all() and (res.material_index[:2, 4:] == 4).all()


# --------------------------------------------------------------------------
# sample data: P:\ngs\isoladicapraia
# --------------------------------------------------------------------------

#: the repository state the sample's tiles were generated from
SAMPLE_COMMIT = "74cf70e"

#: corners, edges, interior, and tiles of 2, 3, 4 and 5 surfaces
SAMPLE_TILES = [(0, 0), (21, 0), (0, 21), (21, 21), (10, 0), (0, 10), (21, 10), (10, 21),
                (10, 10), (10, 11), (14, 3), (11, 12), (11, 2), (10, 1), (12, 2), (9, 14)]


@pytest.fixture(scope="module")
def sample(capraia_dir, tmp_path_factory):
    """Settings, sources and a resolver that serves the surface materials of generation time."""
    for f in ("source/satellite.bmp", "source/layermask.bmp", "source/layers.cfg", "data/layers"):
        if not (capraia_dir / f).exists():
            pytest.skip(f"sample data not available: {capraia_dir / f}")
    mats = tmp_path_factory.mktemp("materials")

    def resolve(game_path):
        rel = game_path.replace("/", "\\").lstrip("\\")
        if rel.lower().endswith(".rvmat"):
            name = rel.split("\\")[-1]
            p = mats / name
            if not p.exists():
                try:
                    r = subprocess.run(["git", "-C", str(capraia_dir), "show", f"{SAMPLE_COMMIT}:data/{name}"],
                                       capture_output=True, check=True)
                except (OSError, subprocess.CalledProcessError) as e:
                    pytest.skip(f"cannot read {name} of commit {SAMPLE_COMMIT}: {e}")
                p.write_bytes(r.stdout)
            return p
        return capraia_dir.parents[1].joinpath(*rel.split("\\"))

    settings = tl.LayerSettings.from_values(1024, 10.0, 48, output_root=r"p:\ngs\isoladicapraia")
    src = capraia_dir / "source"
    return dict(settings=settings, satellite=src / "satellite.bmp", mask=src / "layermask.bmp",
                cfg=src / "layers.cfg", resolve=resolve, ref=capraia_dir / "data" / "layers")


def _compare_with_reference(res, ref, tiles):
    """Every written file equals Terrain Builder's; returns counts per kind."""
    counts = {"S": 0, "M": 0, "P": 0}
    for p in res.files:
        theirs = (ref / p.name).read_bytes()
        ours = p.read_bytes()
        kind = p.name[0]
        if kind == "M" and ours != theirs:           # pixel-exact is what is required of mask tiles
            assert np.array_equal(png.decode_png(ours), png.decode_png(theirs)), p.name
        else:
            assert ours == theirs, p.name
        counts[kind] += 1
    # and nothing is missing: the reference has no other rvmat for these tiles
    expected = {f.name for x, y in tiles for f in ref.glob(f"P_{x:03d}-{y:03d}*.rvmat")}
    assert {p.name for p in res.files if p.name[0] == "P"} == expected
    return counts


@pytest.mark.data
def test_capraia_tiles(sample, capraia_wrp, tmp_path):
    res = tl.generate_layers(sample["settings"], sample["satellite"], sample["mask"], sample["cfg"], tmp_path,
                             tiles=SAMPLE_TILES, resolve=sample["resolve"])
    assert res.grid == tl.TileGrid(22, 480, 512, 16, 10240)
    counts = _compare_with_reference(res, sample["ref"], SAMPLE_TILES)
    assert counts["S"] == counts["M"] == len(SAMPLE_TILES) and counts["P"] > 50
    assert sorted(len(v) for v in res.tile_slots.values()).count(5) >= 2
    assert {len(v) for v in res.tile_slots.values()} == {1, 2, 3, 4, 5}
    # mask pixels against the decoded reference, independent of the PNG writer
    grid = res.grid
    mask = tl.read_bmp(sample["mask"])
    table = tl.build_colour_table(
        tl.legend_palette(png.read_png(sample["resolve"](r"ngs\isoladicapraia\source\map_legend.png"))),
        tl.read_layer_set(sample["cfg"], sample["resolve"]).pure_colors)
    for x, y in [(10, 1), (9, 14), (21, 21)]:
        mt = tl.mask_tile(mask, grid, x, y, table, 6)
        assert np.array_equal(mt.pixels, png.read_png(sample["ref"] / tl.mask_name(x, y)))
    # material grid: same name per cell as the WRP (the numbering differs for a subset)
    ours = np.array(res.materials, dtype=object)[res.material_index]
    theirs = np.array(capraia_wrp.materials, dtype=object)[capraia_wrp.material_index]
    done = res.material_index != 0
    # the last tile row and column hang over the map edge: only 16 of their 48 cells are on the map
    assert done.sum() == 11 * 48 * 48 + 4 * 48 * 16 + 16 * 16
    assert (ours[done] == theirs[done]).all()


@pytest.mark.data
def test_capraia_full_map_slow(sample, capraia_wrp, tmp_path):
    """All 484 tiles and the whole material grid (about 20 s; deselect with ``-k "not slow"``)."""
    res = tl.generate_layers(sample["settings"], sample["satellite"], sample["mask"], sample["cfg"], tmp_path,
                             resolve=sample["resolve"])
    tiles = [(x, y) for y in range(22) for x in range(22)]
    counts = _compare_with_reference(res, sample["ref"], tiles)
    assert counts == {"S": 484, "M": 484, "P": 1774}
    assert res.materials == list(capraia_wrp.materials)
    assert res.material_index.shape == capraia_wrp.material_index.shape == (1024, 1024)
    assert np.array_equal(res.material_index, capraia_wrp.material_index)

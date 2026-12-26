import io
import pickle

import numpy as np
import pytest
from PIL import Image

import paa
import paa.pillow  # noqa: F401  (registers the format)
from paa import dxt, transform
from paa._lz import lzss_decompress
from paa._lzss import lzss_pack
from paa.cli import main


def gradient(w=64, h=64, alpha=None):
    y, x = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 4), np.uint8)
    img[..., 0] = x * 255 // max(w - 1, 1)
    img[..., 1] = y * 255 // max(h - 1, 1)
    img[..., 2] = 128
    img[..., 3] = 255 if alpha is None else alpha
    return img


def test_as_rgba_accepts_many_shapes():
    assert paa.as_rgba(np.zeros((4, 8), np.uint8)).shape == (4, 8, 4)
    grey_alpha = paa.as_rgba(np.dstack([np.full((4, 4), 9, np.uint8), np.full((4, 4), 7, np.uint8)]))
    assert grey_alpha[0, 0].tolist() == [9, 9, 9, 7]
    assert paa.as_rgba(np.full((4, 4, 3), 0.5))[0, 0].tolist() == [128, 128, 128, 255]
    assert paa.as_rgba(Image.new("RGB", (8, 4), (1, 2, 3)))[0, 0].tolist() == [1, 2, 3, 255]
    with pytest.raises(paa.PaaError):
        paa.as_rgba(np.zeros((4, 4, 5), np.uint8))


def test_default_rule_picks_the_format_from_alpha():
    assert paa.encode(gradient()).format is paa.Format.DXT1
    half = gradient(alpha=np.tile(np.array([0, 255], np.uint8), 32)[None, :].repeat(64, 0))
    assert paa.encode(half).format is paa.Format.DXT1
    soft = gradient(alpha=(np.arange(64, dtype=np.uint8) * 4)[None, :].repeat(64, 0))
    assert paa.encode(soft).format is paa.Format.DXT5
    assert paa.encode(soft, format="ARGB4444").format is paa.Format.ARGB4444
    assert paa.encode(soft, format=paa.Format.AI88).format is paa.Format.AI88
    assert paa.encode(gradient(8, 2)).format is paa.Format.ARGB1555        # too small for DXT


def test_mipmap_chain():
    tex = paa.encode(gradient(256, 64), "x_co.paa")
    assert [(m.width, m.height) for m in tex.mipmaps] == [(256, 64), (128, 32), (64, 16), (32, 8), (16, 4)]
    assert len(paa.encode(gradient(), "x_co.paa", mipmaps=False).mipmaps) == 1
    tex = paa.encode(gradient(16, 16), "x_4444.paa")
    assert [m.width for m in tex.mipmaps] == [16, 8, 4, 2, 1]


def test_round_trip_through_bytes(tmp_path):
    src = gradient(128, 128)
    tex = paa.write(tmp_path / "g_co.paa", src)
    back = paa.read(tmp_path / "g_co.paa")
    assert back.format is paa.Format.DXT1 and back.size == (128, 128) and len(back.mipmaps) == len(tex.mipmaps)
    assert back.to_bytes() == (tmp_path / "g_co.paa").read_bytes()
    assert np.abs(back.to_numpy().astype(int) - src.astype(int)).mean() < 4
    assert paa.read(io.BytesIO(back.to_bytes())).size == (128, 128)
    assert back.average_color[3] == 255


def test_lzo_is_optional():
    src = gradient(256, 256)
    plain = paa.encode(src, "x_co.paa", lzo=False)
    assert not any(m.lzo for m in plain.mipmaps)
    assert paa.read(plain.to_bytes()).mipmaps[0].data == plain.mipmaps[0].data
    if paa.lzo_available():
        packed = paa.encode(src, "x_co.paa")
        assert packed.mipmaps[0].lzo and len(packed.to_bytes()) < len(plain.to_bytes())
        assert paa.read(packed.to_bytes()).mipmaps[0].data == plain.mipmaps[0].data


def test_errors():
    with pytest.raises(paa.PaaError):
        paa.read(b"\x00\x00\x00\x00\x00\x00")
    with pytest.raises(paa.PaaError):
        paa.read(b"")
    with pytest.raises(paa.PaaError):
        paa.encode(gradient(8, 2), "x_co.paa")                  # DXT needs 4 pixels
    assert paa.encode(gradient(12, 12)).format is paa.Format.ARGB1555   # not a power of two: no DXT


def test_hints():
    assert paa.hint_for("a/b/rock_NOHQ.paa").format == "DXT5"
    assert paa.hint_for("rock_nohq.paa").swizzle == ("1-R", "1-A", "G", "B")
    assert paa.hint_for("x_dt.png").mipmap_filter == "fadeout" and paa.hint_for("x_dt.png").swizzle[0] == "1"
    assert paa.hint_for("plain.paa") is paa.DEFAULT
    assert paa.hint_for("x_lco.paa").autoreduce and not paa.hint_for("x_lco.paa").dyn_range
    custom = paa.Hint(format="DXT5", dyn_range=False)
    assert paa.encode(gradient(), "x_co.paa", hint=custom).format is paa.Format.DXT5


def test_swizzle_and_restore():
    img = gradient(alpha=77)
    codes = paa.hint_for("x_nohq.paa").swizzle_codes
    stored = transform.swizzle(img, codes)
    assert np.array_equal(stored[..., 3], 255 - img[..., 0]) and np.array_equal(stored[..., 0], 255 - img[..., 3])
    assert np.array_equal(transform.restore(stored, codes), img)
    lost = transform.restore(transform.swizzle(img, (8, 1, 2, 3)), (8, 1, 2, 3))
    assert (lost[..., 3] == 255).all() and np.array_equal(lost[..., :3], img[..., :3])


def test_halving():
    img = np.zeros((2, 2, 4), np.uint8)
    img[..., :3] = [[[1, 1, 1], [2, 2, 2]], [[2, 2, 2], [2, 2, 2]]]
    img[..., 3] = 255
    assert transform.halve(img, "box")[0, 0].tolist() == [1, 1, 2, 255]     # 7/4: red, green down; blue nearest
    see = img.copy()
    see[0, 0] = (200, 200, 200, 0)
    assert transform.halve(see, "alpha")[0, 0, :3].tolist() == [2, 2, 2]     # the invisible pixel adds no colour
    assert transform.halve(see, "box")[0, 0, 0] > 2


def test_dxt_blocks_of_flat_colours():
    img = np.zeros((4, 4, 4), np.uint8)
    img[...] = (255, 0, 0, 255)
    block = np.frombuffer(dxt.encode_dxt1(img), np.uint8)
    assert block[:4].tobytes() == bytes.fromhex("00f800f8") and not block[4:].any()
    img[:2, :, 3] = 0
    block = np.frombuffer(dxt.encode_dxt1(img), np.uint8)
    assert block[4:].tobytes() == bytes.fromhex("ffff0000")                 # top half transparent
    five = np.frombuffer(dxt.encode_dxt5(img), np.uint8)
    assert five[:2].tolist() == [255, 0] and len(five) == 16


def test_lzss_pack_round_trip():
    rng = np.random.default_rng(1)
    for data in (b"", b"a", b"abcabcabcabcabcabc" * 40, bytes(rng.integers(0, 4, 3000, dtype=np.uint8)),
                 bytes(rng.integers(0, 256, 500, dtype=np.uint8)), b" " * 100):
        packed = lzss_pack(data)
        if data:
            assert lzss_decompress(packed, 0, len(data), signed_checksum=True)[0] == data


def test_pillow_plugin(tmp_path):
    img = Image.fromarray(gradient(64, 64), "RGBA")
    img.save(tmp_path / "p_co.paa")
    back = Image.open(tmp_path / "p_co.paa")
    assert back.format == "PAA" and back.size == (64, 64) and back.mode == "RGBA"
    assert back.info["paa_format"] == "DXT1" and back.info["mipmaps"] == 5
    assert np.abs(np.asarray(back).astype(int) - gradient(64, 64).astype(int)).mean() < 4
    buf = io.BytesIO()
    img.save(buf, format="PAA", paa_format="DXT5", mipmaps=False)
    tex = paa.read(buf.getvalue())
    assert tex.format is paa.Format.DXT5 and len(tex.mipmaps) == 1
    assert paa.read(tmp_path / "p_co.paa").to_pil().size == (64, 64)


@pytest.mark.parametrize("name, picture", [
    ("p_co.paa", gradient(64, 64)),
    ("p_ca.paa", gradient(64, 64, alpha=(np.arange(64, dtype=np.uint8) * 4)[None, :].repeat(64, 0))),
    ("p_4444.paa", gradient(64, 64)),
    # stored 4x4: the file is larger than its pixels, so mapping it by mistake raises no error
    ("p_mco.paa", np.full((64, 64, 3), (200, 40, 90), np.uint8)),
])
@pytest.mark.filterwarnings("error")
def test_pillow_opens_the_decoded_pixels(tmp_path, name, picture):
    path = tmp_path / name
    paa.write(path, picture)
    want = paa.read(path).to_numpy()
    with Image.open(path) as img:
        assert np.array_equal(np.asarray(img), want)
    with open(path, "rb") as f:
        assert np.array_equal(np.asarray(Image.open(f)), want)
        assert not f.closed                                  # the caller's file stays open
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(path.read_bytes()))), want)
    with Image.open(path) as img:
        assert np.array_equal(np.asarray(pickle.loads(pickle.dumps(img))), want)
    path.unlink()                                            # nothing keeps the file open


def test_command_line(tmp_path, capsys):
    Image.fromarray(gradient(32, 32), "RGBA").save(tmp_path / "c_ca.png")
    assert main(["convert", str(tmp_path / "c_ca.png")]) == 0
    assert "DXT5 32x32, 4 mipmaps" in capsys.readouterr().out
    assert main(["info", str(tmp_path / "c_ca.paa")]) == 0
    out = capsys.readouterr().out
    assert "DXT5 32x32" in out and "average colour" in out
    assert main(["convert", str(tmp_path / "c_ca.paa"), str(tmp_path / "back.png"), "--level", "1"]) == 0
    assert Image.open(tmp_path / "back.png").size == (16, 16)
    assert main(["info", str(tmp_path / "nothing.paa")]) == 1


def test_compiled_and_numpy_compression_agree():
    assert dxt.accelerated()             # numba is a requirement
    rng = np.random.default_rng(3)
    pictures = []
    noise = rng.integers(0, 256, (32, 32, 4), dtype=np.uint8)
    pictures.append(noise)
    few = rng.integers(0, 4, (32, 32, 4), dtype=np.uint8) * 60                # blocks of few colours, many ties
    few[..., 3] = rng.choice(np.array([0, 100, 200, 255], np.uint8), (32, 32))
    pictures.append(few)
    smooth = gradient(32, 32, alpha=(np.arange(32, dtype=np.uint8) * 8)[None, :].repeat(32, 0))
    pictures.append(smooth)
    opaque = noise.copy()
    opaque[..., 3] = 255
    pictures.append(opaque)
    for img in pictures:
        blocks = dxt._blocks(img)
        for weights in dxt.WEIGHTS.values():
            for force in (False, True):
                slow = dxt._each_distinct(blocks, lambda part: dxt._colour_blocks_some(part, force, weights), 8)
                assert np.array_equal(dxt._colour_blocks(blocks, force, weights), slow)
        alpha = blocks[:, :, 3]
        assert np.array_equal(dxt._alpha_blocks(alpha), dxt._each_distinct(alpha, dxt._alpha_blocks_some, 8))

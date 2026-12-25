"""The files in ``tests/data`` are pairs: a picture and the texture the game's converter made of it.
Writing must give the same bytes; reading must give sensible pixels."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import paa

DATA = Path(__file__).parent / "data"
PAIRS = sorted(p.stem for p in DATA.glob("*.paa"))


def _picture(stem):
    return np.asarray(Image.open(DATA / f"{stem}.png").convert("RGBA"))


@pytest.mark.parametrize("stem", PAIRS)
def test_writes_the_same_bytes(stem):
    theirs = (DATA / f"{stem}.paa").read_bytes()
    mine = paa.encode(_picture(stem), f"{stem}.paa")
    ref = paa.read(theirs)
    assert mine.format == ref.format
    assert list(mine.tags) + ["OFFS"] == list(ref.tags)
    assert [(m.width, m.height, m.lzo) for m in mine.mipmaps] == [(m.width, m.height, m.lzo) for m in ref.mipmaps]
    for i, (a, b) in enumerate(zip(mine.mipmaps, ref.mipmaps)):
        assert a.data == b.data, f"level {i}"
    assert mine.to_bytes() == theirs


@pytest.mark.parametrize("stem", PAIRS)
def test_reads_and_rewrites(stem):
    data = (DATA / f"{stem}.paa").read_bytes()
    tex = paa.read(data)
    assert tex.to_bytes() == data
    assert tex.size == (tex.mipmaps[0].width, tex.mipmaps[0].height)
    for m in tex.mipmaps:
        px = m.to_numpy()
        assert px.shape == (m.height, m.width, 4) and px.dtype == np.uint8


def test_formats_by_suffix():
    got = {stem.split("_")[-1]: paa.read(DATA / f"{stem}.paa").format.name
           for stem in PAIRS if stem.startswith("rgbasmooth_")}
    assert got == {"co": "DXT1", "ca": "DXT5", "lco": "DXT1", "lca": "DXT5", "nohq": "DXT5", "no": "DXT1",
                   "dt": "DXT1", "smdi": "DXT1", "as": "DXT1", "sky": "DXT5", "mc": "DXT5", "raw": "ARGB1555",
                   "4444": "ARGB4444", "88": "AI88", "non": "DXT5", "can": "DXT5", "cat": "DXT5", "nofhq": "DXT5",
                   "noex": "ARGB4444", "pr": "DXT5"}


def test_decoded_pixels_are_close_to_the_picture():
    for stem, limit in (("rgbasmooth_lca", 6.0), ("rgbasmooth_4444", 6.0)):
        src = _picture(stem).astype(np.int32)
        got = paa.read(DATA / f"{stem}.paa").to_numpy().astype(np.int32)
        assert np.abs(got[..., :3] - src[..., :3]).mean() < limit, stem


def test_swizzled_normal_map_reads_back_as_the_picture():
    src = _picture("rgbasmooth_nohq").astype(np.int32)
    tex = paa.read(DATA / "rgbasmooth_nohq.paa")
    assert tex.swizzle == (5, 4, 2, 3)                      # A = 1-R, R = 1-A
    raw = tex.to_numpy(raw=True).astype(np.int32)
    back = tex.to_numpy().astype(np.int32)
    assert np.array_equal(back[..., 0], 255 - raw[..., 3]) and np.array_equal(back[..., 3], 255 - raw[..., 0])
    assert np.abs(back[..., 3] - src[..., 3]).mean() < 8


def test_tags():
    tex = paa.read(DATA / "rgbasmooth_ca.paa")
    assert tex.flags == 1 and tex.max_color == (255, 255, 255, 255) and len(tex.average_color) == 4
    assert paa.read(DATA / "rgba1bit_co.paa").flags == 2
    assert "FLAG" not in paa.read(DATA / "lzo_solid256x256_co.paa").tags
    assert paa.read(DATA / "rgbasmooth_sky.paa").swizzle == (6, 1, 4, 3)


def test_lzo_only_on_wide_levels():
    tex = paa.read(DATA / "lzo_solid256x256_co.paa")
    assert [m.lzo for m in tex.mipmaps] == [True] + [False] * (len(tex.mipmaps) - 1)
    assert not paa.read(DATA / "lzo_solid128x256_co.paa").mipmaps[0].lzo
    assert paa.read(DATA / "lzo_solid256x128_co.paa").mipmaps[0].lzo


def test_one_colour_picture_is_stored_small():
    tex = paa.read(DATA / "mip_autoreduceSolid64_lco.paa")
    assert tex.size == (4, 4) and len(tex.mipmaps) == 1

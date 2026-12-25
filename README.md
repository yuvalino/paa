<div align="center">

<img alt="paa" src="https://raw.githubusercontent.com/yuvalino/paa/main/rsc/logo.png" width="96" height="96" />

# paa

**Read and write PAA textures in Python.**

The texture format of Bohemia Interactive's games (Arma, DayZ), with numpy arrays in and out,
a Pillow plug-in and a command line. What it writes is what the game's own converter writes.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/yuvalino/paa/blob/main/LICENSE)

[bisbox](https://github.com/yuvalino/bisbox) ·
[terrainbuilder](https://github.com/yuvalino/terrainbuilder) ·
[buldozer](https://github.com/yuvalino/buldozer)

</div>

```
pip install paa              # numpy only
pip install paa[all]         # with Pillow and LZO
```

Python 3.10 or later.

## Read

```python
import paa

tex = paa.read("rock_co.paa")
tex.format            # Format.DXT1
tex.size              # (1024, 1024)
len(tex.mipmaps)      # 9
tex.average_color     # (r, g, b, a)

pixels = tex.to_numpy()          # (H, W, 4) uint8, R G B A
small = tex.to_numpy(level=3)    # any mipmap
```

`read` takes a path, bytes or an open file. All formats are read: DXT1 to DXT5, ARGB4444,
ARGB1555, ARGB8888 and AI88.

Some textures store their channels moved around: a `_nohq` normal map keeps X in alpha, for
example. `to_numpy()` puts them back, so you get the picture as it was painted;
`to_numpy(raw=True)` gives the stored channels untouched.

## Write

```python
paa.write("grass_co.paa", pixels)
```

`pixels` is an array of shape `(H, W)`, `(H, W, 3)` or `(H, W, 4)` (`uint8`, or floats 0..1), or
a Pillow image. Mipmaps, the average colour and the other tags are made for you.

The file name's suffix decides the conversion, exactly as in the game's tools:

| Suffix | Stored as | What happens |
|---|---|---|
| `_co` | DXT1 | colour; alpha below half becomes see-through |
| `_ca` | DXT5 | colour with smooth alpha |
| `_lco`, `_mco`, `_mask` | DXT1 | plain averaging; a one-colour picture is stored 4x4 |
| `_lca`, `_mc` | DXT5 | plain averaging |
| `_nohq` | DXT5 | normal map: X goes to alpha, mipmaps are re-normalised |
| `_no`, `_non`, `_nopx`, `_novhq`, `_nofhq`, `_ns` | DXT1 / DXT5 | other normal-map layouts |
| `_smdi`, `_as`, `_ads`, `_dtsmdi`, `_sm` | DXT1 | channels the shader ignores are set to 1 |
| `_dt`, `_detail`, `_cdt` | DXT1 | detail maps: mipmaps fade to grey |
| `_sky` | DXT5 | sky layout |
| `_raw`, `_1555` | ARGB1555 | no block compression |
| `_4444` | ARGB4444 | |
| `_gs`, `_88` | AI88 | grey and alpha |
| none of these | DXT1, or DXT5 when the alpha is soft | |

`paa.hint_for(name)` shows the rule a name gets, and `paa.HINTS` is the whole list. To set things
yourself:

```python
paa.write("x.paa", pixels, format="DXT5")                 # only the format
paa.write("x.paa", pixels, hint=paa.Hint(format="DXT1", dyn_range=False, mipmap_filter="fadeout"))
tex = paa.encode(pixels, "rock_nohq.paa")                 # in memory: tex.to_bytes()
```

DXT needs a width and height that are powers of two, 4 or more.

### The same files as the game's converter

For the same picture and name, the bytes are the same as `ImageToPAA.exe` writes: the blocks, the
mipmaps, the tags and the compressed streams. That is checked on every suffix (the test data holds
pairs of pictures and converter output).

Two things to know:

- Large DXT levels are LZO-compressed, which needs `python-lzo` (`pip install paa[lzo]`; LZO is
  GPL software). Without it those levels are stored as they are: the file is larger, and every
  reader takes it. `paa.lzo_available()` tells which you have.
- Compression in pure numpy is slower than the native tool: about 3 seconds for a 512x512
  satellite picture, well under a second for flat ones.

## Pillow

```python
import paa.pillow                    # registers the format
from PIL import Image

img = Image.open("rock_co.paa")      # RGBA
img.info["paa_format"], img.info["mipmaps"], img.info["average_color"]

Image.open("grass.png").save("grass_co.paa")
img.save("x.paa", paa_format="DXT5", mipmaps=False)
```

`tex.to_pil()` gives a Pillow image from a texture you already read.

## Command line

```
paa info rock_co.paa
paa convert grass_co.png                  # -> grass_co.paa
paa convert rock_co.paa rock_co.png       # texture to picture (needs Pillow)
paa convert rock_co.paa m3.png --level 3
```

`convert` options: `--format DXT5`, `--no-mipmaps`, `--level N`, `--raw`.

## What is inside

| Module | |
|---|---|
| `paa.file` | the container: tags, mipmaps, reading and `to_bytes()` |
| `paa.codec` | pixel formats and decoding |
| `paa.dxt` | DXT1 / DXT3 / DXT5 compression |
| `paa.transform` | halving, per-level filters, channel swizzle, average colour |
| `paa.hints` | the suffix rules |
| `paa.pillow` | the Pillow plug-in |

Not supported: writing DXT2 and DXT4 (premultiplied alpha), palette textures of the oldest
games, and pictures whose sides are not powers of two in a DXT format.

## Tests

```
pip install -e .[dev]
pytest
```

"""Pillow support.  Importing this module registers the format:

    import paa.pillow
    from PIL import Image

    img = Image.open("rock_co.paa")         # RGBA; img.info has the texture's details
    img.save("grass_co.paa")                # the suffix picks the conversion
    img.save("x.paa", format="PAA", paa_format="DXT5", mipmaps=False)

``img.info``: ``paa_format`` (name), ``mipmaps`` (count), ``average_color``, ``max_color``,
``swizzle``, ``flags``.  Save options are those of :func:`paa.encode` (``hint``, ``mipmaps``,
``lzo``), with the format as ``paa_format``.
"""
from __future__ import annotations

import io
import os

import numpy as np
from PIL import Image, ImageFile

from .codec import Format
from .file import read
from .writer import encode

__all__ = ["PaaImageFile"]

_TYPES = {int(f).to_bytes(2, "little") for f in Format}


def _accept(prefix: bytes) -> bool:
    return prefix[:2] in _TYPES and (prefix[2:6] == b"GGAT" or prefix[2:4] == b"\0\0")


class PaaImageFile(ImageFile.ImageFile):
    format = "PAA"
    format_description = "Bohemia Interactive texture"

    def _open(self) -> None:
        try:
            tex = read(self.fp.read())
        except ValueError as e:
            raise SyntaxError(str(e)) from None
        pixels = tex.to_numpy()
        self._size = (tex.width, tex.height)
        self._mode = "RGBA"
        self.info.update(paa_format=tex.format.name, mipmaps=len(tex.mipmaps), average_color=tex.average_color,
                         max_color=tex.max_color, swizzle=tex.swizzle, flags=tex.flags)
        self.fp = io.BytesIO(np.ascontiguousarray(pixels).tobytes())
        self.tile = [ImageFile._Tile("raw", (0, 0) + self.size, 0, ("RGBA", 0, 1))] if hasattr(ImageFile, "_Tile") \
            else [("raw", (0, 0) + self.size, 0, ("RGBA", 0, 1))]


def _save(im: Image.Image, fp, filename) -> None:
    info = dict(im.encoderinfo)
    options = {k: info[k] for k in ("hint", "mipmaps", "lzo") if k in info}
    if info.get("paa_format"):
        options["format"] = info["paa_format"]
    name = info.get("name")
    if name is None and filename:
        name = os.path.basename(os.fsdecode(filename))
    tex = encode(np.asarray(im.convert("RGBA")), name, **options)
    fp.write(tex.to_bytes())


Image.register_open(PaaImageFile.format, PaaImageFile, _accept)
Image.register_save(PaaImageFile.format, _save)
Image.register_extensions(PaaImageFile.format, [".paa", ".pac"])

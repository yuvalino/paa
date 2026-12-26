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
    _pixels: bytes | None = None         # decoded, until load() hands them over; None after unpickling

    def _open(self) -> None:
        try:
            tex = read(self.fp.read())
        except ValueError as e:
            raise SyntaxError(str(e)) from None
        self._size = (tex.width, tex.height)
        self._mode = "RGBA"
        self.info.update(paa_format=tex.format.name, mipmaps=len(tex.mipmaps), average_color=tex.average_color,
                         max_color=tex.max_color, swizzle=tex.swizzle, flags=tex.flags)
        self._pixels = tex.to_numpy().tobytes()

    def load(self):
        if self._pixels is not None:
            # hand Pillow the decoded pixels in place of the file, which is closed if Pillow opened it
            if self.fp and self._exclusive_fp:
                self.fp.close()
            self.fp = io.BytesIO(self._pixels)
            self._pixels = None
            self.tile = [("raw", (0, 0) + self.size, 0, ("RGBA", 0, 1))]
        return super().load()

    def load_seek(self, pos: int) -> None:
        """Having this method keeps Pillow from memory-mapping the file on disk: for a "raw" tile it
        would take the bytes of the .paa itself as the pixels."""
        self.fp.seek(pos)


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

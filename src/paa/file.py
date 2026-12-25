"""The PAA container: type word, tags, palette, mipmaps.

Layout (little endian):

* ``u16`` type word (:class:`~paa.codec.Format`);
* tags, each ``"GGAT"``, a four-letter name stored reversed, ``u32`` length, payload;
* ``u16`` palette entry count and that many B, G, R triplets (always 0 in these formats);
* mipmaps, largest first: ``u16`` width, ``u16`` height, ``u24`` stored size, data.  Bit 15 of the
  width of a DXT mipmap means its data is an LZO1X stream; other formats are LZSS packed;
* ``u16`` 0, ``u16`` 0 closes the list.
"""
from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ._lz import DecompressError, lzo1x_decompress, lzss_decompress
from .codec import Format, PaaError, decode_pixels, encoded_size

__all__ = ["Paa", "Mipmap", "read", "TAG_ORDER"]

#: The order tags are written in.
TAG_ORDER = ("AVGC", "MAXC", "FLAG", "SWIZ", "PROC", "OFFS")


@dataclass
class Mipmap:
    """One level of a texture.  ``data`` is what the file stores for it once the stream
    compression is undone: DXT blocks, or packed 16 / 32 bit pixels."""
    width: int
    height: int
    #: bytes as stored in the file
    stored: bytes = field(repr=False, default=b"")
    #: the stored bytes are an LZO1X stream (DXT formats only)
    lzo: bool = False
    format: Format = field(repr=False, default=Format.DXT1)
    _data: bytes | None = field(repr=False, default=None)

    @property
    def data(self) -> bytes:
        if self._data is None:
            want = encoded_size(self.format, self.width, self.height)
            raw = self.stored
            try:
                if self.format.is_dxt:
                    if self.lzo:
                        raw, _ = lzo1x_decompress(raw, 0, want)
                    elif len(raw) != want:
                        raise PaaError(f"{self.format.name} mipmap {self.width}x{self.height}: "
                                       f"{len(raw)} bytes, expected {want}")
                else:
                    raw, _ = lzss_decompress(raw, 0, want, check=False)
            except DecompressError as e:
                raise PaaError(f"mipmap {self.width}x{self.height}: {e}") from None
            self._data = bytes(raw)
        return self._data

    def to_numpy(self) -> np.ndarray:
        """``(height, width, 4)`` RGBA ``uint8``, exactly as stored (see :meth:`Paa.to_numpy`)."""
        return decode_pixels(self.format, self.data, self.width, self.height)


@dataclass
class Paa:
    """A texture file in memory."""
    format: Format
    mipmaps: list[Mipmap] = field(default_factory=list)
    #: tag name -> payload bytes, in file order
    tags: dict[str, bytes] = field(default_factory=dict)
    palette: bytes = b""

    # ------------------------------------------------------------------ description

    @property
    def width(self) -> int:
        return self.mipmaps[0].width if self.mipmaps else 0

    @property
    def height(self) -> int:
        return self.mipmaps[0].height if self.mipmaps else 0

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height

    def _colour(self, name: str):
        v = self.tags.get(name)
        if not v or len(v) < 4:
            return None
        return v[2], v[1], v[0], v[3]          # stored B, G, R, A

    @property
    def average_color(self) -> tuple[int, int, int, int] | None:
        """``(r, g, b, a)`` 0..255 from the ``AVGC`` tag."""
        return self._colour("AVGC")

    @property
    def max_color(self) -> tuple[int, int, int, int] | None:
        """``(r, g, b, a)`` 0..255 from the ``MAXC`` tag: the brightest value of each channel.
        Stored pixels are relative to it."""
        return self._colour("MAXC")

    @property
    def flags(self) -> int:
        """The ``FLAG`` tag: 0 opaque, 1 alpha that blends, 2 alpha that is on or off."""
        v = self.tags.get("FLAG")
        return struct.unpack_from("<I", v)[0] if v and len(v) >= 4 else 0

    @property
    def swizzle(self) -> tuple[int, int, int, int] | None:
        """The ``SWIZ`` tag: for stored A, R, G, B in that order, which source channel it holds."""
        v = self.tags.get("SWIZ")
        return tuple(v[:4]) if v and len(v) >= 4 else None

    # ------------------------------------------------------------------ pixels

    def to_numpy(self, level: int = 0, *, raw: bool = False) -> np.ndarray:
        """Pixels of one level as ``(height, width, 4)`` RGBA ``uint8``.

        By default the picture is given back as it was before conversion: channels moved by the
        ``SWIZ`` tag are put back and brightness is scaled by ``MAXC``.  ``raw=True`` returns the
        stored texels untouched.
        """
        from .transform import restore
        px = self.mipmaps[level].to_numpy()
        return px if raw else restore(px, self.swizzle, self.max_color)

    def to_pil(self, level: int = 0, *, raw: bool = False):
        """The same as a Pillow image (needs Pillow)."""
        from PIL import Image
        return Image.fromarray(self.to_numpy(level, raw=raw), "RGBA")

    # ------------------------------------------------------------------ bytes

    def to_bytes(self) -> bytes:
        """The file's bytes.  The ``OFFS`` tag is rebuilt from the mipmaps."""
        tags = {k: v for k, v in self.tags.items() if k != "OFFS"}
        head = struct.pack("<H", int(self.format))
        for name, payload in tags.items():
            head += b"GGAT" + name.encode("ascii")[::-1] + struct.pack("<I", len(payload)) + payload
        offs_at = len(head) + 12
        head += b"GGAT" + b"SFFO" + struct.pack("<I", 64) + bytes(64)
        head += struct.pack("<H", len(self.palette) // 3) + self.palette
        out = bytearray(head)
        offsets = []
        for m in self.mipmaps[:16]:
            offsets.append(len(out))
            if len(m.stored) >= 1 << 24:
                raise PaaError("mipmap data does not fit 24 bits")
            w = m.width | 0x8000 if (m.lzo and self.format.is_dxt) else m.width
            out += struct.pack("<HH", w, m.height) + len(m.stored).to_bytes(3, "little") + m.stored
        out += bytes(6)
        struct.pack_into(f"<{len(offsets)}I", out, offs_at, *offsets)
        return bytes(out)

    def save(self, path) -> None:
        Path(path).write_bytes(self.to_bytes())


def read(source) -> Paa:
    """Read a texture from a path, bytes or an open binary file."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        buf = bytes(source)
    elif hasattr(source, "read"):
        buf = source.read()
    else:
        buf = Path(os.fspath(source)).read_bytes()
    if len(buf) < 4:
        raise PaaError("not a PAA file: too small")
    try:
        fmt = Format(struct.unpack_from("<H", buf, 0)[0])
    except ValueError:
        raise PaaError(f"not a PAA file: type 0x{struct.unpack_from('<H', buf, 0)[0]:04X}") from None
    pos = 2
    tags: dict[str, bytes] = {}
    while buf[pos:pos + 4] == b"GGAT":
        if pos + 12 > len(buf):
            raise PaaError("tag runs past the end of the file")
        name = buf[pos + 4:pos + 8][::-1].decode("ascii", "replace")
        (size,) = struct.unpack_from("<I", buf, pos + 8)
        pos += 12
        if pos + size > len(buf):
            raise PaaError(f"tag {name} runs past the end of the file")
        tags[name] = buf[pos:pos + size]
        pos += size
    if pos + 2 > len(buf):
        raise PaaError("file ends before the palette")
    (colours,) = struct.unpack_from("<H", buf, pos)
    pos += 2
    palette = buf[pos:pos + colours * 3]
    pos += colours * 3
    paa = Paa(fmt, [], tags, palette)
    while pos + 4 <= len(buf):
        w, h = struct.unpack_from("<HH", buf, pos)
        pos += 4
        if w == 0 or h == 0:
            break
        lzo = bool(fmt.is_dxt and w & 0x8000)
        if lzo:
            w &= 0x7FFF
        if pos + 3 > len(buf):
            raise PaaError("mipmap header runs past the end of the file")
        size = int.from_bytes(buf[pos:pos + 3], "little")
        pos += 3
        if pos + size > len(buf):
            raise PaaError("mipmap data runs past the end of the file")
        paa.mipmaps.append(Mipmap(w, h, buf[pos:pos + size], lzo, fmt))
        pos += size
    if not paa.mipmaps:
        raise PaaError("no mipmaps")
    return paa
